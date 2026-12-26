# -*- coding: utf-8 -*-
"""训练完成后的自动产物发布：把新注册的权重转换为 ONNX / RKNN 并登记为 model_artifacts。

- ONNX（generic）：轻量、必做；
- RKNN：按环境变量 LABEL_RELEASE_PLATFORMS 配置的平台列表批量转换（如 "rk3568,rk3588"），
  默认不转 RKNN（机器未安装 rknn-toolkit2 时避免产生失败任务）。
"""
from __future__ import annotations

import os
from pathlib import Path

from . import label_store as store
from .models_convert import ConvertManager
from .schemas import ConvertStartRequest

BASE_DIR = Path(__file__).resolve().parent.parent


def release_platforms() -> list[str]:
    raw = os.getenv("LABEL_RELEASE_PLATFORMS", "").strip()
    if not raw:
        return []
    out: list[str] = []
    for part in raw.split(","):
        p = part.strip().lower()
        if p and p in store.RKNN_PLATFORMS and p not in out:
            out.append(p)
    return out


def auto_release(version: str, kind: str, src_path: Path, imgsz: int = 640) -> list[dict]:
    """在训练完成后自动 enqueue 产物转换任务（ONNX 必做 + 配置的 RKNN 平台）。"""
    jobs: list[dict] = []
    if not version or not src_path.is_file():
        return jobs
    if src_path.suffix.lower() not in (".pt", ".pth"):
        return jobs
    converter = ConvertManager(BASE_DIR)
    try:
        onnx_req = ConvertStartRequest(
            path=str(src_path),
            fmt="onnx",
            imgsz=int(imgsz or 640),
            device="cpu",
            kind=kind,
            source_version=version,
            name=src_path.stem,
            output_dir=str(store.MODELS_DIR),
        )
        jobs.append(converter.start(onnx_req))
    except Exception as exc:
        print(f"自动发布 ONNX 失败: {exc}", flush=True)
    for platform in release_platforms():
        try:
            rknn_req = ConvertStartRequest(
                path=str(src_path),
                fmt="rknn",
                imgsz=int(imgsz or 640),
                device="cpu",
                rknn_platform=platform,
                quant="int8",
                kind=kind,
                source_version=version,
                name=f"{src_path.stem}_{platform}",
                output_dir=str(store.MODELS_DIR),
            )
            jobs.append(converter.start(rknn_req))
        except Exception as exc:
            print(f"自动发布 RKNN({platform}) 失败: {exc}", flush=True)
    return jobs
