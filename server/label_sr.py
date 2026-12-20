# -*- coding: utf-8 -*-
"""服务端车牌小图超分辨率（ONNX / CPU）。

用于标注页面「修复清晰」：对已上传的模糊小图做 4 倍超分，结果缓存到
data/enhanced/，不改动原始样本文件，训练仍使用原图。

两个模型可选：
- fast   realesr_general_x4v3.onnx（4.6MB，轻量，单张约 0.01~0.1s）
- strong realesrgan_x4plus.onnx（64MB，RRDBNet 23 层，细节更好，单张约 0.3~2s）
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS = {
    "fast": MODEL_DIR / "realesr_general_x4v3.onnx",
    "strong": MODEL_DIR / "realesrgan_x4plus.onnx",
}
MAX_INPUT = 256  # 超过这个边长先缩小，控制 CPU 耗时

_sessions: dict[str, object] = {}
_input_names: dict[str, str] = {}
_failed: set[str] = set()
_lock = threading.Lock()


def available(model: str = "fast") -> bool:
    path = MODELS.get(model)
    return bool(path and path.exists())


def _get(model: str):
    if model not in MODELS:
        model = "fast"
    if model in _sessions or model in _failed:
        return _sessions.get(model)
    with _lock:
        if model in _sessions or model in _failed:
            return _sessions.get(model)
        path = MODELS[model]
        if not path.exists():
            _failed.add(model)
            return None
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            _sessions[model] = sess
            _input_names[model] = sess.get_inputs()[0].name
            log.info("超分模型加载完成（%s，%s）", model, path.name)
        except Exception as exc:
            _failed.add(model)
            log.warning("超分模型加载失败（%s）: %s", model, exc)
    return _sessions.get(model)


def upscale(bgr: np.ndarray, max_input: int = MAX_INPUT, model: str = "fast"):
    """4 倍超分；失败返回 None。"""
    sess = _get(model)
    if sess is None or bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    if max(h, w) > max_input:
        s = max_input / max(h, w)
        bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]
    if w < 8 or h < 6:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = rgb.transpose(2, 0, 1)[None]
    try:
        y = sess.run(None, {_input_names[model]: x})[0][0]
    except Exception as exc:
        log.debug("超分推理失败: %s", exc)
        return None
    out = np.clip(y.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
