# -*- coding: utf-8 -*-
"""样本采集 / 人工标注 / 训练 / 模型下发（整合自 CCTV Radar Cloud）。

挂载前缀 /api/label，避免与平台原有 /api/models、/api/health 冲突。
设备侧上报接口（samples / devices/model / models/latest / models/{v}/download）
由 main.py 的鉴权中间件放行，或校验 X-Cloud-Token。
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from . import label_rules as rules, label_store as store

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
CLOUD_TOKEN = os.getenv("CLOUD_TOKEN", "").strip()
THREADS = int(os.getenv("CLOUD_THREADS", "64"))
_latest_cache: dict[tuple, tuple[float, dict]] = {}
_latest_lock = threading.Lock()

router = APIRouter(prefix="/api/label", tags=["label"])

_db = None


def startup(db=None) -> None:
    """在平台启动时调用：建表 + 扫描 models 目录登记权重。"""
    global _db
    _db = db
    store.init_db()
    try:
        seed = store.seed_models_from_dir()
        if seed.get("registered"):
            with _latest_lock:
                _latest_cache.clear()
            log.info("标注平台模型 seed 完成：%s", seed)
    except Exception as exc:
        log.warning("标注平台模型 seed 失败: %s", exc)


def _check_token(request: Request) -> None:
    """设置了 CLOUD_TOKEN 时，写操作需带 X-Cloud-Token。"""
    if not CLOUD_TOKEN:
        return
    if request.headers.get("X-Cloud-Token", "") != CLOUD_TOKEN:
        raise HTTPException(status_code=401, detail="invalid cloud token")


def _username(request: Request) -> str:
    """当前登录用户名（由 main.py 鉴权中间件写入 request.state）。"""
    return str(getattr(request.state, "username", "") or "")


def _normalize_text(text: str) -> str:
    return "".join(ch for ch in (text or "").strip().upper() if not ch.isspace())


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()[:64]
    return (request.client.host if request.client else "")[:64]


def _clean_boxes(raw) -> list[dict]:
    """校验并清洗检测框：cls 必须在类别表内，bbox 为归一化 [x, y, w, h]。"""
    if not isinstance(raw, list):
        raise HTTPException(status_code=400, detail="boxes 必须是数组")
    allowed = {c["name"] for c in store.list_det_classes("det")}
    out: list[dict] = []
    for item in raw[:200]:
        if not isinstance(item, dict):
            continue
        cls = str(item.get("cls") or "").strip()
        if cls not in allowed:
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x, y, w, h = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        x = max(0.0, min(x, 1.0))
        y = max(0.0, min(y, 1.0))
        w = max(0.0, min(w, 1.0 - x))
        h = max(0.0, min(h, 1.0 - y))
        if w <= 0.001 or h <= 0.001:
            continue
        out.append({"cls": cls, "bbox": [round(x, 5), round(y, 5), round(w, 5), round(h, 5)]})
    return out


def _clean_plate_boxes(raw) -> list[dict]:
    """车牌检测（YOLO-pose）标注：cls 单/双层，bbox 归一化，quad 四角点。"""
    if not isinstance(raw, list):
        raise HTTPException(status_code=400, detail="boxes 必须是数组")
    out: list[dict] = []
    for item in raw[:50]:
        if not isinstance(item, dict):
            continue
        cls = str(item.get("cls") or "").strip()
        if cls not in rules.PLATE_DET_CLASSES:
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x, y, w, h = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        x = max(0.0, min(x, 1.0))
        y = max(0.0, min(y, 1.0))
        w = max(0.0, min(w, 1.0 - x))
        h = max(0.0, min(h, 1.0 - y))
        if w <= 0.001 or h <= 0.001:
            continue
        quad = item.get("quad")
        pts: list[list[float]] = []
        if isinstance(quad, (list, tuple)) and len(quad) == 4:
            try:
                for p in quad:
                    if not isinstance(p, (list, tuple)) or len(p) != 2:
                        raise ValueError
                    pts.append([
                        round(max(0.0, min(float(p[0]), 1.0)), 5),
                        round(max(0.0, min(float(p[1]), 1.0)), 5),
                    ])
            except (TypeError, ValueError):
                pts = []
        if len(pts) != 4:
            pts = [
                [round(x, 5), round(y, 5)],
                [round(x + w, 5), round(y, 5)],
                [round(x + w, 5), round(y + h, 5)],
                [round(x, 5), round(y + h, 5)],
            ]
        out.append({
            "cls": cls,
            "bbox": [round(x, 5), round(y, 5), round(w, 5), round(h, 5)],
            "quad": pts,
        })
    return out


def _sample_kind(value: str | None) -> str:
    kind = (value or "rec").strip().lower()
    if kind not in ("rec", "det", "pdet"):
        raise HTTPException(status_code=400, detail="未知样本类型（仅支持 rec / det / pdet）")
    return kind


def _device_model_kind(value: str | None) -> str:
    kind = (value or "").strip().lower()
    if kind not in ("det", "pdet", "rec"):
        raise HTTPException(status_code=400, detail="未知模型类型（仅支持 det / pdet / rec）")
    return kind


def _infer_format_from_name(name: str) -> str:
    lowered = (name or "").strip().lower()
    for ext in (".rknn", ".onnx", ".engine", ".pth", ".pt"):
        if lowered.endswith(ext):
            return ext[1:]
    return ""


def _clean_device_model(device_id: str, kind: str, entry: dict,
                        defaults: dict | None = None) -> dict:
    """清洗设备上报的单条模型记录；缺省平台/后端字段回退到设备级上报值。"""
    d = defaults or {}
    model_name = str(entry.get("model") or entry.get("model_name") or "").strip()[:128]
    fmt = str(entry.get("format") or "").strip().lower()[:16] or _infer_format_from_name(model_name)
    return {
        "device_id": device_id,
        "kind": kind,
        "model_name": model_name,
        "sha256": str(entry.get("sha256") or "").strip().lower(),
        "version": str(entry.get("version") or "").strip()[:128],
        "format": fmt,
        "backend": str(entry.get("backend") or d.get("backend") or "").strip().lower()[:32],
        "platform": str(entry.get("platform") or d.get("platform") or "").strip().lower()[:32],
        "accelerator": str(entry.get("accelerator") or d.get("accelerator") or "").strip().lower()[:32],
    }


# ---------- 概览 ----------

@router.get("/health")
def health() -> dict:
    return {"ok": True, "counts": store.counts(), "running_job": store.running_job()}


# ---------- 类别 ----------

def _class_kind(value: str | None) -> str:
    kind = (value or "det").strip().lower()
    if kind not in store.CLASS_KINDS:
        raise HTTPException(status_code=400, detail="类别只用于 det / pdet 模型")
    return kind


@router.get("/classes")
def get_classes(kind: str = "det") -> dict:
    k = _class_kind(kind)
    return {"kind": k, "classes": store.list_det_classes(k)}


@router.post("/classes")
async def save_class(request: Request) -> dict:
    _check_token(request)
    data = await request.json()
    kind = _class_kind(data.get("kind"))
    name = str(data.get("name") or "").strip()
    cn = str(data.get("cn") or "").strip()
    if not name or len(name) > 32 or not name.replace("_", "").replace(" ", "").isalnum():
        raise HTTPException(status_code=400, detail="类别名只能是英文、数字、下划线或空格")
    if len(cn) > 16:
        raise HTTPException(status_code=400, detail="中文名不能超过 16 个字")
    if kind == "pdet" and name not in {c["name"] for c in store.list_det_classes("pdet")}:
        raise HTTPException(status_code=400, detail="车牌检测类别固定为 single/double，只能改中文名")
    store.upsert_det_class(name, cn, kind)
    return {"ok": True, "kind": kind, "classes": store.list_det_classes(kind)}


@router.delete("/classes/{name}")
def remove_class(name: str, request: Request, kind: str = "det") -> dict:
    _check_token(request)
    k = _class_kind(kind)
    if k == "pdet":
        raise HTTPException(status_code=400, detail="车牌检测类别固定为 single/double，不能删除")
    if not store.delete_det_class(name, k):
        raise HTTPException(status_code=400, detail="内置类别不能删除")
    return {"ok": True, "kind": k, "classes": store.list_det_classes(k)}


# ---------- 样本 ----------

@router.post("/samples")
async def upload_sample(
    request: Request,
    file: UploadFile = File(...),
    pred_text: str = Form(""),
    pred_conf: float = Form(0.0),
    pred_color: str = Form(""),
    valid: bool = Form(False),
    source: str = Form("auto"),
    track_id: str = Form(""),
    extra: str = Form(""),
    correct_text: str = Form(""),
    correct_color: str = Form(""),
    device_id: str = Form(""),
    kind: str = Form("rec"),
    boxes: str = Form(""),
    country: str = Form("CN"),
) -> dict:
    _check_token(request)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty image")
    if len(data) > 4 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="image too large")
    kind = _sample_kind(kind)
    tid = None
    if track_id.strip():
        try:
            tid = int(track_id)
        except ValueError:
            tid = None
    extra_obj: dict = {}
    if extra.strip():
        try:
            extra_obj = json.loads(extra)
        except ValueError:
            extra_obj = {"raw": extra[:500]}

    ctext = _normalize_text(correct_text)
    ccolor = correct_color.strip()
    status = "pending"
    clean_boxes: list[dict] | None = None
    if kind in ("det", "pdet"):
        if boxes.strip():
            try:
                raw_boxes = json.loads(boxes)
            except ValueError:
                raise HTTPException(status_code=400, detail="boxes 不是合法 JSON")
            clean_boxes = _clean_plate_boxes(raw_boxes) if kind == "pdet" else _clean_boxes(raw_boxes)
            if source == "correct":
                status = "labeled"
        ctext = ""
        ccolor = ""
    elif ctext:
        if not rules.text_ok(ctext):
            raise HTTPException(status_code=400, detail="纠正后的车牌格式不合法")
        if ccolor and ccolor not in rules.COLORS:
            raise HTTPException(status_code=400, detail="未知车牌颜色")
        status = "labeled"

    sample = await run_in_threadpool(
        store.add_sample,
        data,
        pred_text=_normalize_text(pred_text),
        pred_conf=pred_conf,
        pred_color=pred_color.strip(),
        valid=valid,
        source=source or "auto",
        track_id=tid,
        extra=extra_obj,
        correct_text=ctext,
        correct_color=ccolor,
        status=status,
        device_id=device_id.strip()[:64],
        client_ip=_client_ip(request),
        kind=kind,
        boxes=clean_boxes,
        country=country,
    )
    return sample


@router.get("/samples")
def list_samples(status: str | None = None, limit: int = 200, offset: int = 0,
                 device_id: str | None = None, kind: str = "rec",
                 country: str | None = None, labeled_by: str | None = None,
                 ts_from: float | None = None, ts_to: float | None = None) -> dict:
    limit = max(1, min(int(limit), 500))
    k = _sample_kind(kind)
    c = store.normalize_country(country) if country else None
    return {
        "items": store.list_samples(status=status or None, limit=limit, offset=offset,
                                    device_id=device_id or None, kind=k, country=c,
                                    labeled_by=(labeled_by or "").strip() or None,
                                    ts_from=ts_from, ts_to=ts_to),
        "counts": store.counts(kind=k, country=c),
    }


@router.get("/labelers")
def list_labelers() -> dict:
    """标注人下拉列表：现有账号 + 历史标注记录中出现过的用户名。"""
    names: list[str] = []
    seen: set[str] = set()
    try:
        if _db is not None:
            for u in _db.get_users():
                n = str(u.get("username") or "").strip()
                if n and n not in seen:
                    seen.add(n)
                    names.append(n)
    except Exception:
        pass
    for n in store.list_labelers():
        if n and n not in seen:
            seen.add(n)
            names.append(n)
    return {"items": names}


@router.get("/records")
def list_records(username: str | None = None, kind: str | None = None,
                 action: str | None = None, ts_from: float | None = None,
                 ts_to: float | None = None, limit: int = 100, offset: int = 0) -> dict:
    """标注记录查询：谁/什么时间/对哪个样本做了什么（支持按人、类型、操作、日期过滤）。"""
    limit = max(1, min(int(limit), 500))
    k = _sample_kind(kind) if kind else None
    items, total = store.list_label_records(
        username=(username or "").strip() or None,
        kind=k,
        action=(action or "").strip() or None,
        ts_from=ts_from, ts_to=ts_to,
        limit=limit, offset=max(0, int(offset)),
    )
    return {"items": items, "total": total}


@router.get("/devices")
def list_devices(limit: int = 500, kind: str | None = None,
                 country: str | None = None) -> dict:
    k = _sample_kind(kind) if kind else None
    c = store.normalize_country(country) if country else None
    return {"items": store.list_devices(limit=max(1, min(int(limit), 2000)), kind=k, country=c)}


@router.post("/devices/model")
async def report_device_model(request: Request) -> dict:
    """设备上报当前加载的模型指纹与平台能力（模型名 + 完整 sha256 + 版本 + 平台/后端/格式）。"""
    _check_token(request)
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="请求体不是合法 JSON")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="请求体必须是对象")
    device_id = str(data.get("device_id") or "").strip()[:64]
    if not device_id:
        raise HTTPException(status_code=400, detail="缺少 device_id")
    defaults = {
        "platform": str(data.get("platform") or "").strip().lower()[:32],
        "backend": str(data.get("backend") or "").strip().lower()[:32],
        "accelerator": str(data.get("accelerator") or "").strip().lower()[:32],
    }
    entries: list[dict] = []
    models = data.get("models")
    if isinstance(models, dict):
        for raw_kind, entry in models.items():
            kind = _device_model_kind(raw_kind)
            if isinstance(entry, dict):
                entries.append(_clean_device_model(device_id, kind, entry, defaults))
    else:
        kind = _device_model_kind(data.get("kind"))
        entries.append(_clean_device_model(device_id, kind, data, defaults))
    if not entries:
        raise HTTPException(status_code=400, detail="没有可保存的模型记录")
    if defaults["platform"] or defaults["backend"] or defaults["accelerator"]:
        await run_in_threadpool(
            store.upsert_device,
            device_id,
            platform=defaults["platform"],
            backend=defaults["backend"],
            accelerator=defaults["accelerator"],
        )
    for entry in entries:
        # 模型记录未带平台字段时，用设备级平台信息补齐
        await run_in_threadpool(
            store.upsert_device_model,
            entry["device_id"], entry["kind"],
            model_name=entry["model_name"], sha256=entry["sha256"], version=entry["version"],
            platform=entry["platform"] or defaults["platform"],
            backend=entry["backend"] or defaults["backend"],
            accelerator=entry["accelerator"] or defaults["accelerator"],
            format=entry["format"],
        )
    items = await run_in_threadpool(store.list_device_models, device_id)
    store.annotate_device_models(items)
    return {"ok": True, "items": items}


@router.get("/devices/models")
def list_device_models(device_id: str | None = None) -> dict:
    items = store.list_device_models(device_id or None)
    return {"items": store.annotate_device_models(items)}


@router.get("/countries")
def list_countries() -> dict:
    return {"items": [{"code": c, "name": n} for c, n in store.COUNTRIES],
            "default": store.DEFAULT_COUNTRY}


@router.get("/samples/{sid}/image")
def sample_image(sid: int) -> FileResponse:
    sample = store.get_sample(sid)
    if not sample:
        raise HTTPException(status_code=404, detail="sample not found")
    path = store.sample_image_path(sample)
    if not path.exists():
        raise HTTPException(status_code=404, detail="image missing")
    return FileResponse(str(path), media_type="image/jpeg")


@router.post("/samples/{sid}/label")
async def label_sample(sid: int, request: Request) -> dict:
    _check_token(request)
    uname = _username(request)
    body = await request.json()
    sample = await run_in_threadpool(store.get_sample, sid)
    if not sample:
        raise HTTPException(status_code=404, detail="sample not found")
    if sample.get("kind") in ("det", "pdet"):
        if "boxes" not in body:
            raise HTTPException(status_code=400, detail="缺少检测框 boxes")
        clean = (
            _clean_plate_boxes(body.get("boxes"))
            if sample.get("kind") == "pdet" else _clean_boxes(body.get("boxes"))
        )
        sample = await run_in_threadpool(
            store.label_det_sample, sid, json.dumps(clean, ensure_ascii=False), "labeled",
            uname, f"{len(clean)} 个框",
        )
        return sample
    text = _normalize_text(body.get("correct_text", ""))
    color = (body.get("correct_color") or "").strip()
    if not rules.text_ok(text):
        raise HTTPException(status_code=400, detail="车牌格式不合法（需省份简称+字母+4~5位）")
    if color and color not in rules.COLORS:
        raise HTTPException(status_code=400, detail="未知车牌颜色")
    sample = await run_in_threadpool(store.label_sample, sid, text, color, "labeled",
                                     None, uname, f"{text} {color}".strip())
    if not sample:
        raise HTTPException(status_code=404, detail="sample not found")
    return sample


@router.post("/samples/{sid}/ignore")
def ignore_sample(sid: int, request: Request) -> dict:
    _check_token(request)
    uname = _username(request)
    sample = store.get_sample(sid)
    if not sample:
        raise HTTPException(status_code=404, detail="sample not found")
    if sample.get("kind") in ("det", "pdet"):
        return store.set_sample_status(sid, "ignored", uname, "忽略")
    return store.label_sample(sid, "", "", status="ignored", username=uname, detail="忽略")


@router.post("/samples/{sid}/pending")
def restore_sample(sid: int, request: Request) -> dict:
    _check_token(request)
    uname = _username(request)
    sample = store.get_sample(sid)
    if not sample:
        raise HTTPException(status_code=404, detail="sample not found")
    if sample.get("kind") in ("det", "pdet"):
        return store.set_sample_status(sid, "pending", uname, "退回待标注")
    return store.label_sample(sid, "", "", status="pending", username=uname, detail="退回待标注")


@router.delete("/samples/{sid}")
def delete_sample(sid: int, request: Request) -> dict:
    _check_token(request)
    if not store.delete_sample(sid):
        raise HTTPException(status_code=404, detail="sample not found")
    return {"ok": True}


@router.post("/samples/batch-delete")
async def batch_delete_samples(request: Request) -> dict:
    """批量删除样本。

    - body.ids=[1,2,...]：按 id 列表删除（页面勾选后批量删除）
    - body.filter={status,kind,device_id,country}：按当前筛选删除该状态下的全部样本
    返回 {"ok": True, "deleted": 实际删除条数}。
    """
    _check_token(request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    raw_ids = body.get("ids")
    ids: list[int] = []
    if isinstance(raw_ids, list):
        for v in raw_ids:
            try:
                ids.append(int(v))
            except (TypeError, ValueError):
                continue
    if ids:
        deleted = await run_in_threadpool(store.delete_samples, ids=ids)
        return {"ok": True, "deleted": int(deleted)}
    flt = body.get("filter")
    if not isinstance(flt, dict):
        raise HTTPException(status_code=400, detail="缺少 ids 或 filter")
    status = str(flt.get("status") or "").strip()
    if status not in ("pending", "labeled", "ignored"):
        raise HTTPException(status_code=400, detail="filter.status 仅支持 pending/labeled/ignored")
    kind = _sample_kind(flt.get("kind")) if flt.get("kind") else None
    device_id = str(flt.get("device_id") or "").strip() or None
    country = str(flt.get("country") or "").strip() or None
    deleted = await run_in_threadpool(
        store.delete_samples, status=status, kind=kind,
        device_id=device_id, country=country,
    )
    return {"ok": True, "deleted": int(deleted)}


# ---------- 训练任务 ----------

def _resolve_worker_env() -> tuple[str, str]:
    """训练子进程使用的 Conda 环境与解释器：与平台训练一致，优先使用 Conda 训练环境，
    未找到时回退到当前解释器（Web 服务 venv 需自带 torch/cv2 才能训练）。

    云端管理固定使用 YOLO26 系列模型（yolo26s.pt / yolo26s-plate-detect.pt），
    因此优先解析 YOLO26 环境，其次平台已激活环境，最后回退 YOLOv11 等通用训练环境。
    返回 (环境名, Python 路径)，回退当前解释器时环境名为空。"""
    try:
        from .conda_env import get_conda_python, resolve_env_for_model

        active = ""
        if _db is not None:
            active = _db.get_setting("active_conda_env", "")
        candidates: list[str] = []
        for model_version in ("YOLO26", "YOLO11"):
            env_name = resolve_env_for_model(model_version)
            if env_name and env_name not in candidates:
                candidates.append(env_name)
        if active and active not in candidates:
            candidates.append(active)
        for name in candidates:
            python_exe = get_conda_python(name)
            if python_exe:
                return name, python_exe
    except Exception as exc:
        log.warning("解析训练环境失败，回退当前解释器: %s", exc)
    return "", sys.executable


def _resolve_worker_python() -> str:
    return _resolve_worker_env()[1]


@router.get("/train/python")
def train_python() -> dict:
    """训练子进程将使用的 Conda 环境与 Python（供页面提示用）。"""
    env_name, exe = _resolve_worker_env()
    return {"python": exe, "env": env_name, "fallback": not env_name}


def _clean_device(raw) -> str:
    """规范化训练设备：auto（默认自动选卡）/ cpu / 单卡 "0" / 多卡 "0,1"。"""
    text = str(raw or "").strip().lower()
    if text in ("", "auto"):
        return "auto"
    if text == "cpu":
        return "cpu"
    ids: list[str] = []
    for part in text.split(","):
        part = part.strip()
        if part.isdigit() and part not in ids:
            ids.append(part)
    return ",".join(ids) if ids else "auto"


@router.post("/train")
async def start_train(request: Request) -> dict:
    _check_token(request)
    body = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    kind = _sample_kind(body.get("kind") or "rec")
    country = store.normalize_country(body.get("country"))
    if store.running_job():
        raise HTTPException(status_code=409, detail="已有训练任务在运行")
    labeled = store.labeled_samples(kind=kind, country=country)
    if len(labeled) < 2:
        tip = {
            "det": "已标注检测样本不足（至少 2 条）",
            "pdet": "已标注车牌检测样本不足（至少 2 条）",
        }.get(kind, "已标注样本不足（至少 2 条）")
        raise HTTPException(status_code=400, detail=f"{country} {tip}")

    if kind in ("det", "pdet"):
        params = {
            "kind": kind,
            "epochs": int(body.get("epochs", 20)),
            "lr": float(body.get("lr", 1e-3)),
            "batch_size": int(body.get("batch_size", 8)),
            "imgsz": int(body.get("imgsz", 640)),
            "val_ratio": float(body.get("val_ratio", 0.15)),
            "seed": int(body.get("seed", 42)),
            "version": str(body.get("version") or "").strip(),
            "base_weights": str(body.get("base_weights") or "").strip(),
            "device": _clean_device(body.get("device")),
        }
        params["epochs"] = max(1, min(params["epochs"], 200))
        params["batch_size"] = max(1, min(params["batch_size"], 64))
        params["imgsz"] = max(320, min(params["imgsz"], 1280))
        params["val_ratio"] = max(0.0, min(params["val_ratio"], 0.5))
        module = "server.label_train_det" if kind == "det" else "server.label_train_plate_det"
    else:
        params = {
            "kind": "rec",
            "epochs": int(body.get("epochs", 8)),
            "lr": float(body.get("lr", 1e-4)),
            "batch_size": int(body.get("batch_size", 16)),
            "val_ratio": float(body.get("val_ratio", 0.15)),
            "color_weight": float(body.get("color_weight", 0.2)),
            "seed": int(body.get("seed", 42)),
            "version": str(body.get("version") or "").strip(),
            "device": _clean_device(body.get("device")),
        }
        params["epochs"] = max(1, min(params["epochs"], 100))
        params["batch_size"] = max(1, min(params["batch_size"], 128))
        params["val_ratio"] = max(0.0, min(params["val_ratio"], 0.5))
        module = "server.label_train"

    jid = store.create_job(params, country=country)
    log_path = store.LOGS_DIR / f"job_{jid}.log"
    store.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    python_exe = _resolve_worker_python()
    try:
        with open(log_path, "ab") as lf:
            subprocess.Popen(
                [python_exe, "-m", module, "--job", str(jid)],
                cwd=str(BASE_DIR),
                stdout=lf,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except Exception as exc:
        store.update_job(jid, status="failed", error=f"启动训练进程失败: {exc}",
                         finished_at=time.time())
        raise HTTPException(status_code=500, detail=f"启动训练进程失败: {exc}")
    return {"ok": True, "job_id": jid, "params": params}


@router.get("/train/jobs")
def list_jobs(limit: int = 20, country: str | None = None) -> dict:
    c = store.normalize_country(country) if country else None
    jobs = store.list_jobs(limit=max(1, min(int(limit), 100)), country=c)
    for job in jobs:
        job["log"] = _job_log(job, tail=2000)
    return {"items": jobs, "running": store.running_job()}


@router.get("/train/jobs/{jid}")
def get_job(jid: int, tail: int = 4000) -> dict:
    job = store.get_job(jid)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    job["log"] = _job_log(job, tail=tail)
    return job


def _job_log(job: dict, tail: int = 4000) -> str:
    path = store.LOGS_DIR / f"job_{job['id']}.log"
    if path.exists():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            return text[-tail:]
        except OSError:
            pass
    return (job.get("log") or "")[-tail:]


# ---------- 模型版本 ----------

def _converted_artifacts(model: dict) -> list[dict]:
    """列出该模型已转换出的其他格式产物（与源权重同目录、同名前缀的导出文件/目录）。"""
    out: list[dict] = []
    src = Path(str(model.get("path") or ""))
    stem = src.stem
    if not stem or not store.MODELS_DIR.exists():
        return out
    for entry in sorted(store.MODELS_DIR.iterdir()):
        name = entry.name
        if name == src.name or not (name.startswith(stem + ".") or name.startswith(stem + "_")):
            continue
        try:
            rel = str(entry.relative_to(BASE_DIR)).replace("\\", "/")
        except ValueError:
            rel = str(entry)
        out.append({"name": name, "path": rel, "is_dir": entry.is_dir()})
    return out


def _load_artifact_meta(artifact: dict) -> dict | None:
    """读取产物配套的 meta.json；文件不存在时返回 None。"""
    raw = str(artifact.get("meta_path") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = BASE_DIR / p
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _source_model_meta(kind: str, imgsz: int = 640) -> dict:
    """源权重（.pt/.pth）的 meta，供客户端校验输入尺寸与类别。"""
    if kind == "rec":
        return {
            "input": [1, 3, rules.INPUT_H, rules.INPUT_W],
            "mean": rules.MEAN,
            "std": rules.STD,
            "chars": len(rules.PLATE_CHARS),
            "colors": len(rules.COLORS),
        }
    names = [c["name"] for c in store.list_det_classes(kind)] if kind in store.CLASS_KINDS else []
    return {
        "imgsz": int(imgsz or 640),
        "num_classes": len(names),
        "names": {str(i): n for i, n in enumerate(names)},
    }


def _source_weight_payload(model: dict, kind: str, fmt: str, platform: str, backend: str) -> dict:
    """把 active 源权重记录整理为带格式/平台字段的返回结构（兼容旧字段）。"""
    payload = dict(model)
    suffix = Path(str(model.get("path") or "")).suffix.lower().lstrip(".")
    payload["format"] = fmt or (suffix if suffix in ("pt", "pth") else "pt")
    payload["platform"] = platform or "generic"
    payload["quant"] = ""
    payload["backend"] = backend or ""
    try:
        weight = Path(str(model.get("path") or ""))
        payload["size"] = weight.stat().st_size if weight.is_file() else 0
    except OSError:
        payload["size"] = 0
    try:
        imgsz = int((model.get("metrics") or {}).get("imgsz") or 640)
    except (TypeError, ValueError):
        imgsz = 640
    payload["meta"] = _source_model_meta(kind, imgsz)
    return payload


def _latest_cache_get(key: tuple, ttl: float = 3.0) -> dict | None:
    now = time.time()
    with _latest_lock:
        hit = _latest_cache.get(key)  # type: ignore[arg-type]
        if hit and now - hit[0] < ttl:
            return hit[1]
    return None


def _latest_cache_set(key: tuple, payload: dict) -> None:
    with _latest_lock:
        _latest_cache[key] = (time.time(), payload)  # type: ignore[index]


def _trigger_auto_convert(kind: str, fmt_req: str, plat_req: str, quant_req: str) -> None:
    """按客户端需求触发后台自动转换（onnx/rknn）。"""
    if fmt_req not in ("onnx", "rknn"):
        return
    try:
        from . import label_auto_convert

        auto_imgsz = rules.INPUT_H if kind == "rec" else 640
        if kind in store.CLASS_KINDS:
            # 按请求平台取该平台被路由到的激活源模型（平台专用 > 通用）
            active_auto = store.latest_model(kind, platform=plat_req)
            if active_auto:
                try:
                    auto_imgsz = int((active_auto.get("metrics") or {}).get("imgsz") or 640)
                except (TypeError, ValueError):
                    auto_imgsz = 640
        label_auto_convert.maybe_auto_convert(
            kind=kind, fmt=fmt_req, platform=plat_req, quant=quant_req,
            imgsz=auto_imgsz,
        )
    except Exception as exc:
        log.warning("触发自动转换失败: %s", exc)


@router.get("/models")
def list_models(kind: str | None = None) -> dict:
    items = store.list_models(kind=kind or None)
    artifacts = store.list_artifacts(kind=kind or None)
    by_source: dict[str, list[dict]] = {}
    for art in artifacts:
        by_source.setdefault(art["source_version"], []).append(art)
    for model in items:
        model["converted"] = _converted_artifacts(model)
        model["artifacts"] = by_source.get(model["version"], [])
    return {"items": items}


@router.get("/models/latest")
def latest_model(request: Request, kind: str = "rec", platform: str = "", format: str = "",
                 backend: str = "", accelerator: str = "",
                 device_id: str = "", quant: str = "") -> JSONResponse:
    """按客户端能力下发最新模型。

    - 不带 platform/format：保持旧行为，返回当前 active 的 .pt/.pth 源权重；
    - 带参数：pt/pth/torch 返回源权重；其他格式按 (kind, platform, format) 查
      model_artifacts（精确 > 同代兼容 > 通用，fp16 > int8 > 空）；
    - 找不到匹配产物（含文件缺失/sha 与记录不一致的失效产物）时返回 {"model": null}，
      记录一条「缺失模型请求」，并触发后台按需自动转换为客户端所需格式，转换完成后
      客户端下次轮询即可拉取。
    """
    plat_req = str(platform or "").strip().lower()
    fmt_req = str(format or "").strip().lower()
    backend_req = str(backend or "").strip().lower()
    accel_req = str(accelerator or "").strip().lower()
    quant_req = str(quant or "").strip().lower()
    client_ip = _client_ip(request) if request is not None else ""
    legacy = not plat_req and not fmt_req
    cache_key = (kind, plat_req, fmt_req, backend_req, accel_req, quant_req)

    cached = _latest_cache_get(cache_key)
    if cached is not None:
        if cached.get("model") is not None:
            return JSONResponse(cached)
        # 缺失结果不直接复用：需要重新记录一次请求（DB 内按设备去重）
        if legacy:
            return JSONResponse(cached)

    model_payload: dict | None = None
    reason = ""
    need_quant_convert = ""
    if legacy:
        model = store.latest_model(kind=kind)
        model_payload = model
        if not model:
            reason = "云端没有该类型的激活源模型"
    else:
        # 按平台路由：平台专用激活模型优先，其次通用激活模型
        active = store.latest_model(kind=kind, platform=plat_req)
        if not active:
            reason = f"云端没有适用于平台 {plat_req or '通用'} 的 {kind} 激活源模型"
        elif fmt_req in ("",) + store.PT_FORMATS:
            norm_plat = store._norm_platform(plat_req)
            if norm_plat in ("", "x86_64", "amd64", "arm64", "aarch64"):
                model_payload = _source_weight_payload(
                    active, kind, "" if fmt_req == "torch" else fmt_req, plat_req, backend_req
                )
            else:
                reason = f"平台 {plat_req} 不支持源权重格式 {fmt_req or 'pt'}，缺少 {fmt_req or 'pt'} 产物的平台适配"
        else:
            art = store.find_artifact(
                active["version"], kind, fmt_req,
                platform=plat_req, quant=quant_req or None,
            )
            if art:
                art_quant = str(art.get("quant") or "").strip().lower()
                if quant_req and art_quant != quant_req:
                    # 找不到请求的量化产物，先返回其它量化产物兜底，同时后台自动转换目标量化
                    need_quant_convert = quant_req
                    reason = (
                        f"缺少 {plat_req or 'generic'} 平台的 {fmt_req} 产物"
                        f"（量化 {quant_req}，当前回退 {art_quant or '未知'}，源版本 {active['version']}）"
                    )
                meta = _load_artifact_meta(art)
                if meta is None and kind in store.CLASS_KINDS:
                    try:
                        imgsz = int(art.get("imgsz") or (active.get("metrics") or {}).get("imgsz") or 640)
                    except (TypeError, ValueError):
                        imgsz = 640
                    meta = _source_model_meta(kind, imgsz)
                payload = store.artifact_to_model_payload(art, meta)
                payload["backend"] = backend_req
                model_payload = payload
            elif quant_req:
                reason = f"缺少 {plat_req or 'generic'} 平台的 {fmt_req} 产物（量化 {quant_req}，源版本 {active['version']}）"
            else:
                reason = f"缺少 {plat_req or 'generic'} 平台的 {fmt_req} 产物（源版本 {active['version']}）"

    payload = {"model": model_payload}
    _latest_cache_set(cache_key, payload)
    if model_payload is None:
        reason = reason or "没有匹配的模型产物"
        try:
            store.record_model_request(
                kind=kind,
                platform=plat_req,
                format=fmt_req,
                backend=backend_req,
                accelerator=accel_req,
                device_id=device_id,
                client_ip=client_ip,
                reason=reason,
            )
        except Exception as exc:
            log.warning("记录缺失模型请求失败: %s", exc)
        # 按需自动转换：客户端要 onnx/rknn 但云端还没有匹配产物时，后台自动转换并登记
        if not legacy:
            _trigger_auto_convert(kind, fmt_req, plat_req, quant_req)
    elif need_quant_convert and not legacy:
        # 已有其它量化产物兜底返回，但客户端明确要的量化不存在：记录需求并后台转换
        try:
            store.record_model_request(
                kind=kind,
                platform=plat_req,
                format=fmt_req,
                backend=backend_req,
                accelerator=accel_req,
                device_id=device_id,
                client_ip=client_ip,
                reason=reason or f"缺少量化 {need_quant_convert} 产物",
            )
        except Exception as exc:
            log.warning("记录缺失模型请求失败: %s", exc)
        _trigger_auto_convert(kind, fmt_req, plat_req, need_quant_convert)
    return JSONResponse(payload)


@router.get("/models/mismatch")
def models_mismatch() -> dict:
    return {"items": store.device_model_mismatch()}


@router.get("/models/auto-convert")
def auto_convert_status() -> dict:
    """自动转换状态（客户端请求缺失产物时后台按需转换的队列/进度/最近结果）。"""
    try:
        from . import label_auto_convert

        return label_auto_convert.status()
    except Exception as exc:
        return {
            "enabled": False,
            "error": str(exc),
            "running": [],
            "pending": [],
            "queued": 0,
            "failed": [],
            "recent": [],
            "cooldown_seconds": 300,
        }


@router.get("/models/requests")
def list_model_requests(include_resolved: bool = False, limit: int = 200) -> dict:
    """客户端缺失模型请求列表（latest 未命中时自动记录）。"""
    items = store.list_model_requests(
        include_resolved=include_resolved, limit=max(1, min(int(limit), 500))
    )
    return {"items": items, "count": len(items)}


@router.post("/models/requests/{rid}/resolve")
def resolve_model_request(rid: int, request: Request) -> dict:
    _check_token(request)
    return {"ok": bool(store.resolve_model_requests("", "", request_id=rid))}


@router.delete("/models/requests/{rid}")
def remove_model_request(rid: int, request: Request) -> dict:
    _check_token(request)
    if not store.delete_model_request(rid):
        raise HTTPException(status_code=404, detail="request not found")
    return {"ok": True}


def _artifact_file_response(artifact: dict, meta: bool = False):
    if meta:
        raw = str(artifact.get("meta_path") or "").strip()
        if not raw:
            raise HTTPException(status_code=404, detail="meta not found")
        path = Path(raw)
        if not path.is_absolute():
            path = BASE_DIR / path
        if not path.is_file():
            raise HTTPException(status_code=404, detail="meta file missing")
        return JSONResponse(_load_artifact_meta(artifact) or {})
    path = Path(str(artifact.get("path") or ""))
    if not path.is_absolute():
        path = BASE_DIR / path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="artifact file missing")
    return FileResponse(str(path), filename=path.name, media_type="application/octet-stream")


@router.get("/models/artifact/download")
def download_artifact_by_query(request: Request, source_version: str = "", kind: str = "",
                               platform: str = "", format: str = "", quant: str = ""):
    """按 source_version + platform + format + quant 查找并下载产物（source_version 为空时取该类型 active 源版本）。"""
    if not kind:
        raise HTTPException(status_code=400, detail="缺少 kind")
    if not source_version:
        active = store.latest_model(kind=kind, platform=platform)
        if not active:
            raise HTTPException(status_code=404, detail="no active model")
        source_version = active["version"]
    art = store.find_artifact(source_version, kind, format, platform=platform, quant=quant or None)
    if not art:
        raise HTTPException(status_code=404, detail="artifact not found")
    return _artifact_file_response(art, meta=False)


@router.get("/models/artifact/{aid}/download")
def download_artifact(aid: int):
    art = store.get_artifact(aid)
    if not art:
        raise HTTPException(status_code=404, detail="artifact not found")
    return _artifact_file_response(art, meta=False)


@router.get("/models/artifact/{aid}/meta")
def artifact_meta(aid: int):
    art = store.get_artifact(aid)
    if not art:
        raise HTTPException(status_code=404, detail="artifact not found")
    return _artifact_file_response(art, meta=True)


@router.post("/models/{version}/activate")
def activate_model(version: str, request: Request) -> dict:
    _check_token(request)
    model = store.activate_model(version)
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    with _latest_lock:
        _latest_cache.clear()
    return model


@router.get("/models/{version}/download")
def download_model(version: str) -> FileResponse:
    model = store.get_model(version)
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    path = Path(model["path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="model file missing")
    return FileResponse(str(path), filename=path.name, media_type="application/octet-stream")


def _convert_start_one(converter, ConvertStartRequest, model: dict, src: Path, body: dict,
                       fmt: str, platform: str = "") -> dict:
    kind = str(model.get("kind") or "")
    try:
        imgsz = int(body.get("imgsz") or (model.get("metrics") or {}).get("imgsz") or 640)
    except (TypeError, ValueError):
        imgsz = 640
    if fmt == "rknn":
        default_name = f"{src.stem}_{platform}" if platform else src.stem
        default_quant = "fp16"
    else:
        default_name = src.stem
        default_quant = "int8"
    name = str(body.get("name") or "").strip() or default_name
    req = ConvertStartRequest(
        path=str(src),
        fmt=fmt,
        imgsz=imgsz,
        device=str(body.get("device") or "cpu"),
        rknn_platform=platform or str(body.get("rknn_platform") or "rk3588").lower(),
        quant=str(body.get("quant") or default_quant).lower(),
        calibrate=str(body.get("calibrate") or ""),
        kind=kind,
        source_version=str(model.get("version") or ""),
        name=name,
        output_dir=str(store.MODELS_DIR),
    )
    return converter.start(req)


@router.post("/models/{version}/convert")
async def convert_model(version: str, request: Request) -> dict:
    """把云端训练产出的权重转换为其他推理格式并登记为模型产物（复用平台的模型转换子进程）。"""
    _check_token(request)
    model = store.get_model(version)
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    src = Path(str(model.get("path") or ""))
    if not src.exists() or not src.is_file():
        raise HTTPException(status_code=404, detail="模型文件不存在")
    suffix = src.suffix.lower()
    if suffix not in (".pt", ".pth", ".onnx"):
        raise HTTPException(status_code=400, detail=f"不支持的源文件格式：{suffix or '未知'}（仅 .pt / .pth / .onnx）")
    body = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    from .main import converter
    from .schemas import ConvertStartRequest

    kind = str(model.get("kind") or "").lower()
    fmt = str(body.get("fmt") or "onnx").lower()
    if suffix == ".pth" and fmt not in ("onnx", "rknn"):
        raise HTTPException(status_code=400, detail="车牌识别 rec 模型仅支持转换为 onnx / rknn 格式")

    platforms: list[str] = []
    if fmt == "rknn":
        raw_plats = body.get("platforms")
        if isinstance(raw_plats, list) and raw_plats:
            platforms = [str(p).strip().lower() for p in raw_plats if str(p).strip()]
        else:
            platforms = [str(body.get("rknn_platform") or "rk3588").strip().lower()]
        bad = [p for p in platforms if p not in store.RKNN_PLATFORMS]
        if bad:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的 RKNN 目标平台：{', '.join(bad)}（允许：{', '.join(store.RKNN_PLATFORMS)}）",
            )
        # 去重保持顺序
        seen: set[str] = set()
        platforms = [p for p in platforms if not (p in seen or seen.add(p))]
    else:
        platforms = [""]

    # 非 RKNN 格式（如 engine/onnx）对 rec 无意义
    if kind == "rec" and fmt not in ("onnx", "rknn"):
        raise HTTPException(status_code=400, detail="车牌识别 rec 模型仅支持转换为 onnx / rknn 格式")

    jobs: list[dict] = []
    try:
        for plat in platforms:
            b = dict(body)
            if fmt == "rknn":
                # RKNN 产物名统一带上平台后缀（量化后缀由 convert_worker 按实际 int8/fp16 追加），
                # 避免自定义名称或批量转换时不同平台产物互相覆盖
                base_name = str(body.get("name") or "").strip() or src.stem
                if not base_name.endswith(f"_{plat}"):
                    base_name = f"{base_name}_{plat}"
                b["name"] = base_name
            jobs.append(_convert_start_one(converter, ConvertStartRequest, model, src, b, fmt, plat))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    with _latest_lock:
        _latest_cache.clear()
    if len(jobs) == 1:
        return jobs[0]
    return {"ok": True, "jobs": jobs, "job_id": jobs[0]["job_id"], "state": "queued"}
