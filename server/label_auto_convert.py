# -*- coding: utf-8 -*-
"""客户端请求缺失产物时的按需自动转换。

当 `/api/label/models/latest` 因缺少匹配产物返回 null 时，自动把当前激活源版本
后台转换为客户端需要的格式（onnx / rknn）并登记为 model_artifacts，无需人工点转换。
若已有其它量化产物兜底返回（例如客户端明确要 int8，但只有 fp16），也会在后台自动
转换目标量化产物；转换完成后客户端下次轮询即可切换到请求的量化版本。

- 后台单线程串行执行，避免多个 RKNN 转换同时占满 CPU；
- 同一目标（源版本+类型+格式+平台+量化）去重，避免客户端轮询重复入队；
- 转换失败后有冷却时间（默认 300 秒）再允许重试（客户端继续轮询会自动再次触发）；
- 请求的量化实际回退成其它量化（如 int8 自检未通过回退 fp16）时，进入较长冷却
  （默认 21600 秒），避免反复空转重转；
- 环境变量：LABEL_AUTO_CONVERT=0 可关闭；LABEL_AUTO_CONVERT_COOLDOWN 调整冷却秒数；
  LABEL_AUTO_CONVERT_FALLBACK_COOLDOWN 调整量化回退冷却（默认 21600 秒）；
  LABEL_AUTO_CONVERT_TIMEOUT 控制单个任务等待超时（默认 1800 秒）。
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from pathlib import Path

from . import label_store as store
from .schemas import ConvertStartRequest

log = logging.getLogger(__name__)

AUTO_FORMATS = ("onnx", "rknn")
_queue: "queue.Queue[dict]" = queue.Queue()
_pending: set[tuple] = set()
_items: dict[tuple, dict] = {}
_active: dict[tuple, dict] = {}
_failed_at: dict[tuple, float] = {}
_fallback_until: dict[tuple, float] = {}
_last_error: dict[tuple, str] = {}
_last_result: dict[tuple, dict] = {}
_lock = threading.Lock()
_worker_started = False
_worker_lock = threading.Lock()


def _enabled() -> bool:
    return os.getenv("LABEL_AUTO_CONVERT", "1").strip().lower() not in ("0", "false", "off", "no")


def _cooldown_sec() -> float:
    try:
        return max(10.0, float(os.getenv("LABEL_AUTO_CONVERT_COOLDOWN", "300")))
    except ValueError:
        return 300.0


def _fallback_cooldown_sec() -> float:
    try:
        return max(_cooldown_sec(), float(os.getenv("LABEL_AUTO_CONVERT_FALLBACK_COOLDOWN", "21600")))
    except ValueError:
        return 21600.0


def _job_timeout_sec() -> float:
    try:
        return max(60.0, float(os.getenv("LABEL_AUTO_CONVERT_TIMEOUT", "1800")))
    except ValueError:
        return 1800.0


def _target(kind: str, fmt: str, plat: str, quant: str) -> str:
    q = f"/{quant}" if quant else ""
    return f"{kind}/{fmt}/{plat or 'generic'}{q}"


def _update_active(key: tuple, **fields) -> None:
    with _lock:
        if key in _active:
            _active[key].update(fields)
            _active[key]["updated_at"] = time.time()


def _worker_main() -> None:
    global _worker_started
    try:
        from .main import converter
    except Exception as exc:
        log.warning("初始化自动转换器失败: %s", exc)
        # 允许下次请求重新拉起转换线程
        with _worker_lock:
            _worker_started = False
        return
    while True:
        item = _queue.get()
        key = item["key"]
        with _lock:
            info = dict(_items.get(key) or {})
            _active[key] = {
                **info,
                "state": "running",
                "message": "准备转换",
                "progress": 0.0,
                "job_id": "",
                "started_at": time.time(),
                "updated_at": time.time(),
            }
        ok = False
        result: dict = {}
        err = ""
        try:
            ok, result = _run_one(converter, item, key)
        except Exception as exc:
            err = str(exc)
            log.warning("自动转换异常（%s）: %s", key, exc)
        finally:
            with _lock:
                _pending.discard(key)
                _active.pop(key, None)
                target = info.get("target") or "/".join(str(x) for x in key[:4])
                finished_at = time.time()
                if ok:
                    _failed_at.pop(key, None)
                    _fallback_until.pop(key, None)
                    _last_error.pop(key, None)
                    _last_result[key] = {
                        "target": target,
                        "ok": True,
                        "skipped": bool(result.get("skipped")),
                        "output": str(result.get("output") or ""),
                        "quant": str(result.get("quant") or info.get("quant") or ""),
                        "finished_at": finished_at,
                    }
                else:
                    msg = err or str(result.get("message") or "转换失败")
                    _failed_at[key] = finished_at
                    _last_error[key] = msg
                    if result.get("quant_fallback"):
                        _fallback_until[key] = finished_at + _fallback_cooldown_sec()
                    _last_result[key] = {
                        "target": target,
                        "ok": False,
                        "error": msg,
                        "quant": str(result.get("quant") or ""),
                        "finished_at": finished_at,
                    }
                if len(_last_result) > 32:
                    old_keys = sorted(
                        _last_result,
                        key=lambda k: _last_result[k].get("finished_at") or 0,
                    )[:-32]
                    for old_key in old_keys:
                        _last_result.pop(old_key, None)
                _queue.task_done()


def _run_one(converter, item: dict, key: tuple | None = None) -> tuple[bool, dict]:
    version = item["source_version"]
    kind = item["kind"]
    fmt = item["format"]
    plat = item["platform"]
    quant = item["quant"]
    target = _target(kind, fmt, plat, quant)
    # 已存在满足本次请求的量化产物（可能是其他并发任务刚生成的）则直接跳过；
    # 若 find_artifact 只是回退到其它量化（如请求 int8 但只有 fp16），仍需继续转换。
    existing = store.find_artifact(version, kind, fmt, platform=plat, quant=quant or None)
    if existing is not None:
        existing_q = str(existing.get("quant") or "").strip().lower()
        if not quant or existing_q == quant:
            if key is not None:
                _update_active(key, state="completed", message="产物已存在，跳过转换", progress=100.0)
            return True, {"skipped": True, "quant": existing_q or quant}
    source = item.get("source") or ""
    if not source or not Path(source).is_file():
        msg = f"源权重不存在：{source}"
        if key is not None:
            _update_active(key, state="error", message=msg)
        log.warning("自动转换跳过（源权重不存在）：%s %s", target, source)
        return False, {"message": msg}
    try:
        job = converter.start(
            ConvertStartRequest(
                path=source,
                fmt=fmt,
                imgsz=int(item.get("imgsz") or 640),
                device="cpu",
                rknn_platform=plat or "rk3588",
                quant=quant or ("fp16" if fmt == "rknn" else "int8"),
                calibrate="",
                kind=kind,
                source_version=version,
                name=item.get("name") or Path(source).stem,
                output_dir=str(store.MODELS_DIR),
            )
        )
    except Exception as exc:
        msg = f"自动转换启动失败：{exc}"
        if key is not None:
            _update_active(key, state="error", message=msg)
        log.warning("自动转换启动失败（%s）: %s", target, exc)
        return False, {"message": msg}
    jid = job.get("job_id") or ""
    if key is not None:
        _update_active(key, job_id=jid, message="转换任务已启动")
    log.info("客户端请求缺失模型，已自动开始转换：%s（源版本 %s，job=%s）", target, version, jid)
    deadline = time.time() + _job_timeout_sec()
    last_state = ""
    last_msg = ""
    while time.time() < deadline:
        st = converter.status(jid)
        state = str(st.get("state") or "")
        msg = str(st.get("message") or "")
        if state in ("completed", "error", "stopped") or state != last_state or msg != last_msg:
            last_state, last_msg = state, msg
            if key is not None:
                _update_active(
                    key,
                    state=state or "running",
                    message=msg or "转换中",
                    progress=st.get("progress"),
                )
        if state == "completed":
            actual_q = str(st.get("quant") or "").strip().lower()
            if quant and actual_q and actual_q != quant:
                msg = f"请求量化 {quant} 未生成（实际产物 {actual_q}，可能自检未通过已回退）"
                if key is not None:
                    _update_active(key, state="error", message=msg, progress=st.get("progress"))
                log.warning("自动转换量化未达成：%s（job=%s）: %s", target, jid, msg)
                return False, {"message": msg, "quant_fallback": True, "quant": actual_q}
            log.info("自动转换完成：%s -> %s（job=%s）", target, st.get("output"), jid)
            return True, st
        if state in ("error", "stopped"):
            log.warning("自动转换失败：%s（job=%s）: %s", target, jid, st.get("message"))
            return False, st
        time.sleep(2.0)
    log.warning("自动转换超时：%s（job=%s）", target, jid)
    if key is not None:
        _update_active(key, state="error", message="转换超时")
    return False, {"message": "转换超时"}


def _ensure_worker() -> None:
    global _worker_started
    with _worker_lock:
        if _worker_started:
            return
        _worker_started = True
        threading.Thread(target=_worker_main, daemon=True, name="label-auto-convert").start()


def maybe_auto_convert(kind: str, fmt: str, platform: str = "", quant: str = "",
                       imgsz: int = 640) -> tuple | None:
    """检查是否需要为客户端请求自动转换产物；需要时入队并返回去重 key。"""
    if not _enabled():
        return None
    kind = (kind or "").strip().lower()
    fmt = (fmt or "").strip().lower()
    plat = (platform or "").strip().lower()
    if kind not in ("det", "pdet", "rec") or fmt not in AUTO_FORMATS:
        return None
    plat_req = plat
    if fmt == "rknn":
        if not plat or plat not in store.RKNN_PLATFORMS:
            return None
    else:
        plat = ""
    # 源模型按请求平台路由（如 rk3568 的专用检测模型）；产物平台仍按 format 决定（onnx 为 generic）
    active = store.latest_model(kind, platform=plat_req)
    if not active:
        return None
    source = Path(str(active.get("path") or ""))
    if not source.is_file() or source.suffix.lower() not in (".pt", ".pth", ".onnx"):
        return None
    version = str(active.get("version") or "")
    if not version:
        return None
    quant = (quant or "").strip().lower()
    if fmt == "rknn":
        # RKNN 默认优先转换/下发 fp16（INT8 对 YOLO 输出层易失真）
        if quant not in ("int8", "fp16"):
            quant = "fp16"
    else:
        quant = ""
    # 已有完全匹配的产物则无需转换；若只是 find_artifact 回退到其它量化（如请求 int8 只有 fp16），
    # 仍需继续排队转换目标量化产物。
    existing = store.find_artifact(version, kind, fmt, platform=plat, quant=quant or None)
    if existing is not None:
        existing_q = str(existing.get("quant") or "").strip().lower()
        if not quant or existing_q == quant:
            return None
    try:
        resolved_imgsz = int(imgsz or (active.get("metrics") or {}).get("imgsz") or 640)
    except (TypeError, ValueError):
        resolved_imgsz = 640
    name = f"{source.stem}_{plat}" if fmt == "rknn" else source.stem
    key = (version, kind, fmt, plat or "generic", quant)
    now = time.time()
    summary = {
        "target": _target(kind, fmt, plat, quant),
        "kind": kind,
        "format": fmt,
        "platform": plat or "generic",
        "quant": quant,
        "source_version": version,
        "imgsz": resolved_imgsz,
        "queued_at": now,
    }
    with _lock:
        if key in _pending:
            already = True
        elif now < _fallback_until.get(key, 0.0):
            # 之前请求的量化自检未通过并回退成其它量化，较长冷却期内不再重复转换
            return None
        else:
            last = _failed_at.get(key)
            if last and now - last < _cooldown_sec():
                return None
            _pending.add(key)
            _items[key] = summary
            already = False
    if already:
        # 任务已在队列/进行中；若转换线程曾异常退出则拉起重试（不会重复入队）
        _ensure_worker()
        return None
    try:
        _ensure_worker()
        _queue.put({
            "key": key,
            "source_version": version,
            "kind": kind,
            "format": fmt,
            "platform": plat,
            "quant": quant,
            "imgsz": resolved_imgsz,
            "name": name,
            "source": str(source),
        })
    except Exception:
        with _lock:
            _pending.discard(key)
            _items.pop(key, None)
        raise
    log.info("已把缺失产物加入自动转换队列：%s（源版本 %s）", summary["target"], version)
    return key


def status() -> dict:
    """返回自动转换状态（队列/进行中/最近结果/失败冷却），供管理页与接口展示。"""
    now = time.time()
    with _lock:
        active = [dict(v) for v in _active.values()]
        queued_items = [
            dict(v) for k, v in _items.items()
            if k in _pending and k not in _active
        ]
        failed = []
        for key, ts in _failed_at.items():
            item = _items.get(key) or {}
            retry_in = max(0.0, _cooldown_sec() - (now - ts))
            fb_until = _fallback_until.get(key) or 0.0
            if fb_until > now:
                retry_in = max(retry_in, fb_until - now)
            failed.append({
                "target": item.get("target") or "/".join(str(x) for x in key[:4]),
                "error": _last_error.get(key) or "",
                "failed_at": ts,
                "retry_in": retry_in,
            })
        recent = []
        for key, res in _last_result.items():
            row = dict(res)
            item = _items.get(key) or {}
            row.setdefault("target", item.get("target") or "")
            recent.append(row)
        recent.sort(key=lambda x: x.get("finished_at") or 0, reverse=True)
    return {
        "enabled": _enabled(),
        "running": sorted(active, key=lambda x: x.get("started_at") or 0),
        "pending": sorted(queued_items, key=lambda x: x.get("queued_at") or 0),
        "queued": len(queued_items),
        "failed": sorted(failed, key=lambda x: x.get("failed_at") or 0, reverse=True),
        "recent": recent[:10],
        "cooldown_seconds": _cooldown_sec(),
    }
