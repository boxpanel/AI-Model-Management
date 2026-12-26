# -*- coding: utf-8 -*-
"""客户端请求缺失产物时的按需自动转换。

当 `/api/label/models/latest` 因缺少匹配产物返回 null 时，自动把当前激活源版本
后台转换为客户端需要的格式（onnx / rknn）并登记为 model_artifacts，无需人工点转换。

- 后台单线程串行执行，避免多个 RKNN 转换同时占满 CPU；
- 同一目标（源版本+类型+格式+平台+量化）去重，避免客户端轮询重复入队；
- 转换失败后有冷却时间（默认 300 秒）再允许重试；
- 环境变量：LABEL_AUTO_CONVERT=0 可关闭；LABEL_AUTO_CONVERT_COOLDOWN 调整冷却秒数；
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
_failed_at: dict[tuple, float] = {}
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


def _job_timeout_sec() -> float:
    try:
        return max(60.0, float(os.getenv("LABEL_AUTO_CONVERT_TIMEOUT", "1800")))
    except ValueError:
        return 1800.0


def _worker_main() -> None:
    try:
        from .main import converter
    except Exception as exc:
        log.warning("初始化自动转换器失败: %s", exc)
        return
    while True:
        item = _queue.get()
        key = item["key"]
        ok = False
        try:
            ok = bool(_run_one(converter, item))
        except Exception as exc:
            log.warning("自动转换异常（%s）: %s", key, exc)
        finally:
            with _lock:
                _pending.discard(key)
                if ok:
                    _failed_at.pop(key, None)
                else:
                    _failed_at[key] = time.time()
            _queue.task_done()


def _run_one(converter, item: dict) -> bool:
    version = item["source_version"]
    kind = item["kind"]
    fmt = item["format"]
    plat = item["platform"]
    quant = item["quant"]
    target = f"{kind}/{fmt}/{plat or 'generic'}"
    # 已存在满足本次请求的量化产物（可能是其他并发任务刚生成的）则直接跳过
    if store.find_artifact(version, kind, fmt, platform=plat, quant=quant or None) is not None:
        return True
    source = item.get("source") or ""
    if not source or not Path(source).is_file():
        log.warning("自动转换跳过（源权重不存在）：%s %s", target, source)
        return False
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
        log.warning("自动转换启动失败（%s）: %s", target, exc)
        return False
    jid = job.get("job_id") or ""
    log.info("客户端请求缺失模型，已自动开始转换：%s（源版本 %s，job=%s）", target, version, jid)
    deadline = time.time() + _job_timeout_sec()
    while time.time() < deadline:
        st = converter.status(jid)
        state = st.get("state")
        if state == "completed":
            log.info("自动转换完成：%s -> %s（job=%s）", target, st.get("output"), jid)
            return True
        if state in ("error", "stopped"):
            log.warning("自动转换失败：%s（job=%s）: %s", target, jid, st.get("message"))
            return False
        time.sleep(2.0)
    log.warning("自动转换超时：%s（job=%s）", target, jid)
    return False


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
    if fmt == "rknn":
        if not plat or plat not in store.RKNN_PLATFORMS:
            return None
    else:
        plat = ""
    active = store.latest_model(kind)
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
    # 只要已有该平台/格式且满足请求量化的产物（或已排队）就不再重复转换
    if store.find_artifact(version, kind, fmt, platform=plat, quant=quant or None) is not None:
        return None
    key = (version, kind, fmt, plat or "generic", quant)
    now = time.time()
    with _lock:
        if key in _pending:
            return None
        last = _failed_at.get(key)
        if last and now - last < _cooldown_sec():
            return None
        _pending.add(key)
    if fmt == "rknn":
        name = f"{source.stem}_{plat}"
    else:
        name = source.stem
    try:
        resolved_imgsz = int(imgsz or (active.get("metrics") or {}).get("imgsz") or 640)
    except (TypeError, ValueError):
        resolved_imgsz = 640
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
    log.info("已把缺失产物加入自动转换队列：%s/%s/%s（源版本 %s）", kind, fmt, plat or "generic", version)
    return key
