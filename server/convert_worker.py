"""模型转换子进程：独立于 Web 服务运行，将权重导出为其他推理格式。

设计目的：
- 转换在独立进程中执行，不阻塞 Web 服务；
- 状态实时原子写入 state 文件，服务端查询该文件即可获取进度；
- 产物默认导出到源文件同目录，自动进入模型仓库列表；
- 支持 YOLO（det/pdet）与车牌识别 CRNN（rec）模型，支持 ONNX 直入与 RKNN INT8 量化；
- 写出 *.meta.json 并在配置了 source_version 时登记 model_artifacts；
- 支持 SIGTERM/SIGINT 优雅停止。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ultralytics export() 支持的格式 -> 产物形态（文件或目录后缀）
# rknn 为瑞芯微 NPU 专用格式，由 rknn-toolkit2 转换（先导出 ONNX 再转换）
FORMAT_INFO = {
    "onnx": {"ext": ".onnx", "dir": False},
    "engine": {"ext": ".engine", "dir": False},
    "torchscript": {"ext": ".torchscript", "dir": False},
    "openvino": {"ext": "_openvino_model", "dir": True},
    "ncnn": {"ext": "_ncnn_model", "dir": True},
    "rknn": {"ext": ".rknn", "dir": False},
}

# RKNN 允许的目标平台
RKNN_PLATFORMS = (
    "rk3562", "rk3566", "rk3568", "rk3576", "rk3588", "rk3588s",
    "rk3399pro", "rk1808", "rv1103", "rv1106", "rv1103b", "rv1106b",
)

# 不同模型的 RKNN 预处理参数（0-255 尺度）
RKNN_PREPROCESS = {
    "det": {"mean": [0, 0, 0], "std": [255, 255, 255]},
    "pdet": {"mean": [0, 0, 0], "std": [255, 255, 255]},
    # rec: (x/255 - 0.588) / 0.193 => mean=149.94, std=49.215
    "rec": {"mean": [149.94, 149.94, 149.94], "std": [49.215, 49.215, 49.215]},
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _infer_kind(config: dict, src_path: Path) -> str:
    kind = str(config.get("kind") or "").strip().lower()
    if kind in ("det", "pdet", "rec"):
        return kind
    name = src_path.name.lower()
    if "plate-detect" in name or "plate_detect" in name or name.startswith("pdet"):
        return "pdet"
    if name.startswith("rec") or name.endswith(".pth") or "plate_rec" in name or "_rec" in name:
        return "rec"
    return "det"


def _onnx_matches_imgsz(onnx_path: Path, imgsz: int) -> bool:
    """判断已有 ONNX 文件的输入尺寸是否与目标 imgsz 一致（不一致时不能复用）。

    YOLO 导出 ONNX 输入为 [1,3,H,W]（或 [1,3,W,H]），末两维之一等于 imgsz 即匹配。
    """
    if not onnx_path.is_file():
        return False
    try:
        import onnx

        model = onnx.load(str(onnx_path))
        for inp in model.graph.input:
            dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            if imgsz in dims:
                return True
        return False
    except Exception:
        return False


def _onnx_matches_rec(onnx_path: Path) -> bool:
    """判断已有 ONNX 是否为车牌识别 CRNN（输入 1x3x48x168，两个输出）。"""
    if not onnx_path.is_file():
        return False
    try:
        import onnx

        model = onnx.load(str(onnx_path))
        dims: list[int] = []
        for inp in model.graph.input:
            dims += [d.dim_value for d in inp.type.tensor_type.shape.dim]
        has_shape = 48 in dims and 168 in dims
        return has_shape and len(model.graph.output) >= 2
    except Exception:
        return False


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _letterbox(img, imgsz: int):
    """等比缩放 + 灰边填充到 imgsz x imgsz。"""
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    r = min(imgsz / float(h), imgsz / float(w))
    nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def _prepare_calib(kind: str, source_version: str, imgsz: int,
                   calibrate: str, base_dir: Path, out_name: str,
                   state: Any) -> str:
    """准备 INT8 校准集，返回校准图片列表 txt 路径；无可用样本时返回空串。

    - 用户通过 calibrate 指定目录/txt 时直接使用；
    - 否则从已标注样本抽取最多 200 张（det/pdet 按 imgsz letterbox，rec resize 168x48），
      存到 label_data/calib/{kind}/{source_version}/。
    """
    if calibrate:
        p = Path(calibrate)
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        if p.is_file() and p.suffix.lower() == ".txt":
            return str(p)
        if p.is_dir():
            exts = (".jpg", ".jpeg", ".png", ".bmp")
            imgs = sorted(q for q in p.rglob("*") if q.suffix.lower() in exts)
            if not imgs:
                return ""
            txt = p / "calib.txt"
            txt.write_text("\n".join(str(q) for q in imgs), encoding="utf-8")
            return str(txt)
        state.update(state="running", message=f"校准集路径不存在：{calibrate}，将回退 FP16")
        return ""
    try:
        from . import label_store as store
        from . import label_rules as rules

        samples = list(store.labeled_samples(kind=kind))
        seen = {it.get("id") for it in samples}

        def _extend(rows: list[dict]) -> None:
            for row in rows:
                rid = row.get("id")
                if rid in seen:
                    continue
                seen.add(rid)
                item = dict(row)
                item["image_path"] = str(store.SAMPLES_DIR / str(item.get("image") or ""))
                samples.append(item)
                if len(samples) >= 400:
                    return

        # 已标注样本不足时用同类型待标注/已忽略样本补齐（INT8 校准只需要图片，不依赖标注）
        if len(samples) < 400:
            _extend(store.list_samples(kind=kind, limit=500))
        # 同类型仍不足时再兜底用其他类型的样本图片
        if len(samples) < 80:
            _extend(store.list_samples(limit=500))
    except Exception as exc:
        state.update(state="running", message=f"读取校准样本失败（{exc}），将回退 FP16")
        return ""
    if not samples:
        return ""
    try:
        import cv2
    except Exception:
        return ""
    tag = source_version or out_name
    calib_dir = store.DATA_DIR / "calib" / kind / tag
    if calib_dir.exists():
        shutil.rmtree(calib_dir, ignore_errors=True)
    calib_dir.mkdir(parents=True, exist_ok=True)
    # 均匀抽样，最多 200 张
    if len(samples) > 200:
        step = len(samples) / 200.0
        samples = [samples[int(i * step)] for i in range(200)]
    written: list[str] = []
    for idx, item in enumerate(samples):
        img_path = Path(str(item.get("image_path") or ""))
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        if kind == "rec":
            out_img = cv2.resize(img, (rules.INPUT_W, rules.INPUT_H))
        else:
            out_img = _letterbox(img, imgsz)
        dst = calib_dir / f"{idx:04d}.jpg"
        if not cv2.imwrite(str(dst), out_img):
            continue
        written.append(str(dst))
    if not written:
        return ""
    txt = calib_dir / "calib.txt"
    txt.write_text("\n".join(written), encoding="utf-8")
    state.update(state="running", message=f"已生成校准集：{len(written)} 张（{calib_dir.name}）")
    return str(txt)


def _source_class_names(src_path: Path | None, kind: str) -> list[str]:
    """从源权重（.pt/.onnx）读取真实类别名，避免基础 COCO 80 类权重被写成 9 类训练标签。"""
    if not src_path or kind == "rec":
        return []
    try:
        from ultralytics import YOLO

        model = YOLO(str(src_path))
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        if isinstance(names, (list, tuple)):
            return [str(x) for x in names]
    except Exception:
        pass
    return []


def _build_meta(kind: str, imgsz: int, names: list[str] | None = None) -> dict:
    """生成与产物配套的 meta（det/pdet 类别以源权重真实类别为准，取不到时回退类别表）。"""
    if kind == "rec":
        try:
            from . import label_rules as rules

            return {
                "input": [1, 3, rules.INPUT_H, rules.INPUT_W],
                "mean": rules.MEAN,
                "std": rules.STD,
                "chars": len(rules.PLATE_CHARS),
                "colors": len(rules.COLORS),
            }
        except Exception:
            return {"input": [1, 3, 48, 168], "mean": 0.588, "std": 0.193, "chars": 78, "colors": 5}
    cls_names: list[str] = [str(n) for n in (names or [])]
    if not cls_names:
        try:
            from . import label_store as store

            cls_names = [c["name"] for c in store.list_det_classes(kind)]
        except Exception:
            cls_names = []
    if not cls_names:
        try:
            from . import label_rules as rules

            cls_names = list(rules.PLATE_DET_CLASSES if kind == "pdet" else rules.DET_CLASSES)
        except Exception:
            cls_names = []
    return {
        "imgsz": int(imgsz),
        "num_classes": len(cls_names),
        "names": {str(i): n for i, n in enumerate(cls_names)},
    }


def _write_meta(kind: str, imgsz: int, out_path: Path, src_path: Path | None = None) -> Path:
    meta = _build_meta(kind, imgsz, _source_class_names(src_path, kind))
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def _with_legacy_numpy_promotion(fn):
    """NumPy 2 的 type promotion 会导致 rknn auto_hybrid 不保留任何浮点层，兼容切换为 legacy。"""
    import numpy as np

    getter = getattr(np, "_get_promotion_state", None)
    setter = getattr(np, "_set_promotion_state", None)
    if not getter or not setter:
        return fn()
    try:
        prev = getter()
    except Exception:
        return fn()
    if prev == "legacy":
        return fn()
    try:
        setter("legacy")
    except Exception:
        return fn()
    try:
        return fn()
    finally:
        try:
            setter(prev)
        except Exception:
            pass


def _onnx_output_names(onnx_path: Path) -> list[str]:
    """读取 ONNX 图输出张量名（YOLO 为 output0，车牌识别为 chars/color）。"""
    try:
        import onnx

        model = onnx.load(str(onnx_path))
        return [str(o.name) for o in model.graph.output if getattr(o, "name", "")]
    except Exception:
        return []


def _cfg_layer_names(lines: list[str]) -> set[str]:
    """从 quantization.cfg 的 quantize_parameters 段提取层/张量名（用于校验注入的名字存在）。"""
    keys: set[str] = set()
    in_section = False
    section_indent = 0
    child_indent: int | None = None
    for line in lines:
        if not line.strip():
            continue
        if not in_section:
            m = re.match(r"^(\s*)quantize_parameters\s*:\s*$", line)
            if m:
                in_section = True
                section_indent = len(m.group(1))
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= section_indent:
            break
        m = re.match(r"^\s*(?:['\"]?)(.+?)(?:['\"]?)\s*:\s*$", line)
        if not m:
            continue
        if child_indent is None:
            child_indent = indent
        if indent == child_indent:
            keys.add(m.group(1).strip())
    return keys


def _inject_custom_quantize_float16(cfg_path: Path, layer_names: list[str]) -> list[str]:
    """把指定输出张量写入 hybrid 量化配置的 custom_quantize_layers，保持 float16。

    rknn-toolkit2 2.x 生成的 *.quantization.cfg 使用顶层 custom_quantize_layers 字典：
        custom_quantize_layers:
          output0: float16

    YOLO 检测输出在 RKNN 里会多出一个 "-rs" 量化节点（实际做 Concat/量化的层）：
    bbox（可达数百）与置信度（0~1）拼在同一个输出张量里，若只把 output0 设为
    float16，合并后的 "-rs" 层仍按 bbox 数值范围做 int8 量化（scale≈1.8），
    置信度会被全部量化成 0。两个名字都要固定为 float16（仅注入 cfg 里存在的层）。
    """
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except Exception:
        return []
    lines = text.splitlines()
    existing_layers = _cfg_layer_names(lines)
    names: list[str] = []
    for n in layer_names:
        n = str(n or "").strip()
        if not n:
            continue
        for cand in (n, f"{n}-rs"):
            if existing_layers and cand not in existing_layers:
                continue
            if cand not in names:
                names.append(cand)
    if not names:
        return []
    header_idx = None
    header_indent = 0
    inline = ""
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)custom_quantize_layers\s*:\s*(.*)$", line)
        if m:
            header_idx = i
            header_indent = len(m.group(1))
            inline = m.group(2).strip()
            break
    added: list[str] = []
    if header_idx is None:
        insert_at = len(lines)
        base_indent = 0
        for i, line in enumerate(lines):
            m = re.match(r"^(\s*)quantize_parameters\s*:", line)
            if m:
                insert_at = i
                base_indent = len(m.group(1))
                break
        block = [f"{' ' * base_indent}custom_quantize_layers:"]
        for n in names:
            block.append(f"{' ' * (base_indent + 2)}{json.dumps(n, ensure_ascii=False)}: float16")
            added.append(n)
        lines[insert_at:insert_at] = block
    else:
        if inline:
            # 行内写法（如 {}）改为块格式后再追加
            lines[header_idx] = f"{' ' * header_indent}custom_quantize_layers:"
        existing_keys: set[str] = set()
        j = header_idx + 1
        while j < len(lines):
            line = lines[j]
            if line.strip() and not line.startswith(" " * (header_indent + 1)):
                break
            m = re.match(r"^\s*(?:['\"]?)([^'\":]+?)(?:['\"]?)\s*:\s*\S+", line)
            if m:
                existing_keys.add(m.group(1).strip())
            j += 1
        insert_lines: list[str] = []
        for n in names:
            if n in existing_keys:
                continue
            insert_lines.append(f"{' ' * (header_indent + 2)}{json.dumps(n, ensure_ascii=False)}: float16")
            added.append(n)
        if insert_lines:
            lines[header_idx + 1:header_idx + 1] = insert_lines
    if added:
        cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return added


def _yolo_max_conf(outs: Any, kind: str) -> float:
    """从 YOLO det/pdet 输出中取类别置信度最大值（自动兼容 (C,N) / (N,C) 布局）。"""
    import math

    import numpy as np

    if not outs:
        return 0.0
    try:
        arr = np.asarray(outs[0] if isinstance(outs, (list, tuple)) else outs, dtype=np.float32)
    except Exception:
        return 0.0
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return 0.0
    if arr.shape[0] < arr.shape[1]:
        mat = arr.T
        ch = arr.shape[0]
    else:
        mat = arr
        ch = arr.shape[1]
    if kind == "pdet":
        # YOLO-pose：4 bbox + nc 类别 + 8 关键点（4 点 × 2 坐标），当前 pdet 为 2 类
        nc = 2 if ch >= 14 else max(1, ch - 4)
        nc = min(nc, max(1, ch - 4))
    else:
        nc = max(1, ch - 4)
    scores = mat[:, 4:4 + nc]
    if scores.size == 0:
        return 0.0
    try:
        v = float(np.nanmax(scores))
    except Exception:
        return 0.0
    return v if math.isfinite(v) else 0.0


def _normalize_check_image(img, kind: str, imgsz: int):
    import cv2

    if img is None:
        return None
    if kind == "rec":
        try:
            from . import label_rules as rules

            return cv2.resize(img, (rules.INPUT_W, rules.INPUT_H))
        except Exception:
            return cv2.resize(img, (168, 48))
    if img.shape[0] != imgsz or img.shape[1] != imgsz:
        return _letterbox(img, imgsz)
    return img


def _selftest_images(kind: str, imgsz: int, calib_txt: str,
                     max_calib: int = 3, max_samples: int = 30) -> list[tuple[str, Any]]:
    """收集用于 PC 仿真自检的测试图：优先校准图，再补云端样本原图（寻找有车辆/车牌的图）。"""
    import cv2

    out: list[tuple[str, Any]] = []
    seen: set[str] = set()

    def _add(path: Path, label: str) -> None:
        key = str(path)
        if key in seen or not path.is_file():
            return
        seen.add(key)
        try:
            img = cv2.imread(str(path))
        except Exception:
            img = None
        if img is None:
            return
        norm = _normalize_check_image(img, kind, imgsz)
        if norm is not None:
            out.append((label, norm))

    if calib_txt:
        try:
            for line in Path(calib_txt).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                _add(Path(line), Path(line).name)
                if len(out) >= max_calib:
                    break
        except Exception:
            pass
    try:
        from . import label_store as store

        rows = list(store.list_samples(kind=kind, limit=max_samples))
        if len(rows) < 3:
            rows += list(store.list_samples(limit=max_samples))
        added = 0
        for row in rows:
            image = str(row.get("image") or "").strip()
            if not image:
                continue
            _add(store.SAMPLES_DIR / image, f"sample:{image}")
            added += 1
            if added >= max_samples or len(out) >= max_calib + max_samples:
                break
    except Exception:
        pass
    return out


def _onnx_reference(onnx_path: Path, candidates: list[tuple[str, Any]], kind: str
                    ) -> tuple[int | None, float, list[Any] | None]:
    """用 ONNX 参考模型给候选图打分，选出参考置信度最高的测试图。"""
    try:
        import cv2
        import numpy as np
        import onnxruntime as ort
    except Exception:
        return None, 0.0, None
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
    except Exception:
        return None, 0.0, None
    best_idx: int | None = None
    best_conf = 0.0
    best_outs: list[Any] | None = None
    for idx, (_label, bgr) in enumerate(candidates):
        try:
            if kind == "rec":
                x = (bgr.astype(np.float32) / 255.0 - 0.588) / 0.193
                x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                x = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
            outs = sess.run(None, {in_name: x})
        except Exception:
            continue
        if kind == "rec":
            return idx, 1.0, outs
        conf = _yolo_max_conf(outs, kind)
        if best_idx is None or conf > best_conf:
            best_idx, best_conf, best_outs = idx, conf, outs
            if conf >= 0.85:
                # 已找到高置信度车辆/车牌测试图，无需继续扫描
                break
    return best_idx, best_conf, best_outs


def _selftest_rknn(rknn_obj: Any, kind: str, imgsz: int, calib_txt: str,
                   onnx_out: Path) -> tuple[bool, str]:
    """PC 仿真器推理自检：确认 INT8 模型仍有正常置信度，避免“能转换但恒 0 框”。"""
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        return False, f"自检依赖缺失：{exc}"
    candidates = _selftest_images(kind, imgsz, calib_txt)
    if not candidates:
        return False, "没有可用于自检的校准图/样本图"
    ref_idx, ref_conf, ref_outs = _onnx_reference(onnx_out, candidates, kind)
    if kind == "rec":
        use_idx = ref_idx if ref_idx is not None and 0 <= ref_idx < len(candidates) else 0
        test_items = [(use_idx, candidates[use_idx])]
    elif ref_idx is not None and 0 <= ref_idx < len(candidates):
        test_items = [(ref_idx, candidates[ref_idx])]
    else:
        test_items = list(enumerate(candidates[:3]))
    best_int8 = 0.0
    best_label = ""
    best_outs: list[Any] | None = None
    try:
        if rknn_obj.init_runtime() != 0:
            return False, "PC 仿真器 init_runtime 失败"
        for _idx, (label, bgr) in test_items:
            if kind == "rec":
                arr = np.ascontiguousarray(bgr[None])
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                arr = np.ascontiguousarray(rgb[None])
            outs = rknn_obj.inference(inputs=[arr], data_format=["nhwc"])
            if not outs:
                continue
            if kind == "rec":
                best_outs = list(outs)
                best_label = label
                break
            conf = _yolo_max_conf(outs, kind)
            if conf > best_int8 or best_outs is None:
                best_int8 = conf
                best_label = label
                best_outs = list(outs)
    except Exception as exc:
        return False, f"PC 仿真器推理失败：{exc}"
    if kind == "rec":
        if not best_outs or len(best_outs) < 2:
            return False, f"rec 自检输出数量异常（{0 if not best_outs else len(best_outs)}）"
        try:
            arrs = [np.asarray(o, dtype=np.float32) for o in best_outs]
            for a in arrs:
                if not np.all(np.isfinite(a)) or float(np.max(np.abs(a))) < 1e-4:
                    return False, "rec 自检输出全为 0 或包含非有限值"
            if ref_outs and len(ref_outs) == len(arrs):
                cos_vals: list[float] = []
                for a, b in zip(arrs, ref_outs):
                    af = a.reshape(-1).astype(np.float64)
                    bf = np.asarray(b, dtype=np.float64).reshape(-1)
                    if af.size != bf.size:
                        continue
                    na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
                    if na > 1e-8 and nb > 1e-8:
                        cos_vals.append(float(np.dot(af, bf) / (na * nb)))
                if cos_vals and min(cos_vals) < 0.5:
                    return False, f"rec 输出与 ONNX 参考差异过大（cos={min(cos_vals):.3f}）"
            return True, f"rec 自检通过（{best_label}）"
        except Exception as exc:
            return False, f"rec 自检解析失败：{exc}"
    if ref_idx is not None and ref_outs is not None:
        if ref_conf < 0.15:
            return False, f"未找到高置信度测试图（参考最高 {ref_conf:.3f}，图 {candidates[ref_idx][0]}）"
        # 阈值按参考置信度的比例定（低置信度测试图不能用绝对 0.25 卡死）；
        # 坏模型（置信度全 0）仍然会低于下限 0.12 被拦住
        threshold = max(0.12, ref_conf * 0.6)
        ok = best_int8 >= threshold
        msg = f"测试图 {best_label} 参考置信度 {ref_conf:.3f} / INT8 仿真置信度 {best_int8:.3f}"
    else:
        ok = best_int8 >= 0.20
        msg = f"测试图 {best_label} INT8 仿真最高置信度 {best_int8:.3f}（无 ONNX 参考）"
    return ok, msg


def _rknn_config(rknn_obj: Any, platform: str, prep: dict) -> None:
    rc = rknn_obj.config(
        mean_values=[prep["mean"]],
        std_values=[prep["std"]],
        target_platform=platform,
        # rknn-toolkit2 的 sdpa 融合规则对含 SDPA 注意力模块的模型有 bug，
        # 构建时报 TypeError / IndexError（如 YOLOv11/YOLO26n-pose），官方提示通过
        # disable_rules 禁用这些融合规则
        disable_rules=[
            "fuse_mul_into_sdpa",
            "fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa",
            "fuse_matmul_add_mul_softmax_matmul_to_sdpa",
        ],
    )
    if rc != 0:
        raise RuntimeError("配置 RKNN 参数失败")


def _export_rknn_model(rknn_obj: Any, out: Path) -> None:
    """导出 RKNN 并兼容 toolkit 不同版本的输出路径行为。"""
    out_dir = out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_rknn = {p for p in out_dir.rglob("*.rknn")} if out_dir.exists() else set()
    alt_dir = out.parent / (out.name[:-5] if out.name.lower().endswith(".rknn") else out.name)
    alt_dir.mkdir(parents=True, exist_ok=True)
    if rknn_obj.export_rknn(str(out)) != 0:
        raise RuntimeError("导出 RKNN 模型失败")
    new_rknn = sorted(
        (p for p in out_dir.rglob("*.rknn") if p not in existing_rknn and p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    fresh = [p for p in new_rknn if p != out]
    if fresh:
        if out.exists():
            if out.is_dir():
                shutil.rmtree(out, ignore_errors=True)
            else:
                out.unlink(missing_ok=True)
        fresh[-1].replace(out)
    elif not (out.exists() and out.is_file()):
        candidates = sorted(
            (p for p in out_dir.rglob("*.rknn") if p != out and p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        if candidates:
            if out.exists():
                if out.is_dir():
                    shutil.rmtree(out, ignore_errors=True)
                else:
                    out.unlink(missing_ok=True)
            candidates[-1].replace(out)
    alt_dir = out.parent / (out.name[:-5] if out.name.lower().endswith(".rknn") else out.name)
    if alt_dir.exists() and alt_dir.is_dir():
        shutil.rmtree(alt_dir, ignore_errors=True)


def _build_rknn_fp16(RKNN, out: Path, onnx_out: Path, platform: str, prep: dict) -> None:
    rknn_obj = RKNN(verbose=False)
    try:
        _rknn_config(rknn_obj, platform, prep)
        if rknn_obj.load_onnx(model=str(onnx_out)) != 0:
            raise RuntimeError("加载 ONNX 模型失败")
        if rknn_obj.build(do_quantization=False) != 0:
            raise RuntimeError("构建 FP16 RKNN 模型失败")
        _export_rknn_model(rknn_obj, out)
    finally:
        try:
            rknn_obj.release()
        except Exception:
            pass


def _build_rknn_int8_hybrid(RKNN, out: Path, onnx_out: Path, platform: str, prep: dict,
                            calib_txt: str, kind: str, imgsz: int, state: Any,
                            work_dir: Path) -> tuple[bool, str]:
    """INT8 混合量化：显式将输出层保持 float16，并用 PC 仿真器自检；失败则自动回退尝试。"""
    out = Path(out)
    onnx_out = Path(onnx_out).resolve()
    calib_txt = str(Path(calib_txt).resolve())
    hybrid_err = ""
    skip_auto = False
    # 方案一：hybrid_quantization_step1 → 修改 custom_quantize_layers → step2
    try:
        state.update(state="running", message="正在进行混合量化 step1（生成量化配置）…", progress=48)
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        old_cwd = os.getcwd()
        rknn1 = RKNN(verbose=False)
        try:
            os.chdir(work_dir)
            _rknn_config(rknn1, platform, prep)
            if rknn1.load_onnx(model=str(onnx_out)) != 0:
                raise RuntimeError("加载 ONNX 模型失败")
            ret = _with_legacy_numpy_promotion(
                lambda: rknn1.hybrid_quantization_step1(dataset=calib_txt, proposal=False)
            )
            if ret != 0:
                raise RuntimeError(f"hybrid_quantization_step1 失败（{ret}）")
        finally:
            os.chdir(old_cwd)
            try:
                rknn1.release()
            except Exception:
                pass
        cfg_candidates = sorted(work_dir.rglob("*.quantization.cfg"), key=lambda p: p.stat().st_mtime)
        if not cfg_candidates:
            cfg_candidates = sorted(onnx_out.parent.glob("*.quantization.cfg"), key=lambda p: p.stat().st_mtime)
        if not cfg_candidates:
            raise RuntimeError("未找到 hybrid_quantization_step1 生成的 .quantization.cfg")
        cfg = cfg_candidates[-1]
        base = cfg.name[: -len(".quantization.cfg")] if cfg.name.endswith(".quantization.cfg") else cfg.stem
        model_input = cfg.parent / f"{base}.model"
        data_input = cfg.parent / f"{base}.data"
        if not model_input.is_file() or not data_input.is_file():
            raise RuntimeError("未找到混合量化生成的 .model/.data 文件")
        out_names = _onnx_output_names(onnx_out) or (["chars", "color"] if kind == "rec" else ["output0"])
        injected = _inject_custom_quantize_float16(cfg, out_names)
        if not injected:
            raise RuntimeError(f"未能把输出层写入 custom_quantize_layers（{out_names}）")
        print(f"[hybrid] 输出层保持 float16：{', '.join(injected)}", flush=True)
        state.update(state="running", message=f"混合量化输出层保持 float16：{', '.join(injected)}", progress=58)
        rknn2 = RKNN(verbose=False)
        try:
            ret = _with_legacy_numpy_promotion(
                lambda: rknn2.hybrid_quantization_step2(
                    model_input=str(model_input),
                    data_input=str(data_input),
                    model_quantization_cfg=str(cfg),
                )
            )
            if ret != 0:
                raise RuntimeError(f"hybrid_quantization_step2 失败（{ret}）")
            _export_rknn_model(rknn2, out)
            state.update(state="running", message="正在进行 INT8 模型 PC 仿真器自检…", progress=82)
            ok, msg = _selftest_rknn(rknn2, kind, imgsz, calib_txt, onnx_out)
        finally:
            try:
                rknn2.release()
            except Exception:
                pass
        if ok:
            print(f"[INT8 自检通过] {msg}", flush=True)
            return True, msg
        print(f"[INT8 自检未通过] {msg}", flush=True)
        if any(tag in msg for tag in ("仿真器", "没有可用", "依赖", "未找到高置信度测试图")):
            skip_auto = True
            raise RuntimeError(msg)
        raise RuntimeError(f"自检未通过：{msg}")
    except Exception as exc:
        hybrid_err = str(exc)
        print(f"[hybrid] 显式混合量化失败：{hybrid_err}", flush=True)
        try:
            out.unlink(missing_ok=True)
        except Exception:
            pass
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    if skip_auto:
        return False, hybrid_err
    # 方案二：toolkit 自带 auto_hybrid（兼容不同版本；同样必须通过自检）
    try:
        state.update(
            state="running",
            message=f"显式混合量化失败（{hybrid_err}），尝试 auto_hybrid 并自检…",
            progress=50,
        )
        rknn3 = RKNN(verbose=False)
        try:
            _rknn_config(rknn3, platform, prep)
            if rknn3.load_onnx(model=str(onnx_out)) != 0:
                raise RuntimeError("加载 ONNX 模型失败")
            ret = _with_legacy_numpy_promotion(
                lambda: rknn3.build(do_quantization=True, dataset=calib_txt, auto_hybrid=True)
            )
            if ret != 0:
                raise RuntimeError(f"auto_hybrid 构建失败（{ret}）")
            _export_rknn_model(rknn3, out)
            state.update(state="running", message="正在进行 INT8 模型 PC 仿真器自检…", progress=82)
            ok, msg = _selftest_rknn(rknn3, kind, imgsz, calib_txt, onnx_out)
        finally:
            try:
                rknn3.release()
            except Exception:
                pass
        if ok:
            print(f"[INT8 自检通过/auto_hybrid] {msg}", flush=True)
            return True, f"{msg}（auto_hybrid）"
        print(f"[INT8 自检未通过/auto_hybrid] {msg}", flush=True)
        return False, f"显式混合量化失败：{hybrid_err}；auto_hybrid 自检未通过：{msg}"
    except Exception as exc:
        print(f"[hybrid] auto_hybrid 失败：{exc}", flush=True)
        try:
            out.unlink(missing_ok=True)
        except Exception:
            pass
        return False, f"显式混合量化失败：{hybrid_err}；auto_hybrid 失败：{exc}"


class WorkerState:
    """state 文件读写（临时文件 + rename 原子写，避免读到半截内容）。

    同进程内多线程（进度推进线程与主线程）并发 update 存在读-改-写竞态，
    可能覆盖彼此刚写入的字段，故用线程锁串行化。
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def update(self, **fields: Any) -> None:
        with self._lock:
            data = self.read()
            data.update(fields)
            data["updated_at"] = _utc_now()
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)


def _export_rec_onnx(src_path: Path, onnx_out: Path, state: Any) -> Path:
    """车牌识别 CRNN（myNet_ocr_color）导出 ONNX：输入 1x3x48x168，输出 chars [1,21,78] + color [1,5]。"""
    import torch

    from . import label_rules as rules
    from .label_plate_net import myNet_ocr_color

    state.update(state="running", message="正在导出车牌识别 CRNN 为 ONNX…", progress=12)
    ckpt = torch.load(str(src_path), map_location="cpu")
    if isinstance(ckpt, dict):
        cfg = ckpt.get("cfg")
        state_dict = ckpt.get("state_dict", ckpt)
    else:
        cfg, state_dict = None, ckpt
    net = myNet_ocr_color(
        cfg=cfg, num_classes=len(rules.PLATE_CHARS), export=True, color_num=len(rules.COLORS)
    )
    net.load_state_dict(state_dict, strict=False)
    net.eval()
    dummy = torch.randn(1, 3, rules.INPUT_H, rules.INPUT_W)
    kwargs: dict[str, Any] = dict(
        opset_version=12,
        input_names=["input"],
        output_names=["chars", "color"],
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(net, dummy, str(onnx_out), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(net, dummy, str(onnx_out), **kwargs)
    return onnx_out


def main() -> int:
    parser = argparse.ArgumentParser(description="模型转换子进程")
    parser.add_argument("--config", required=True, help="转换配置 JSON 文件路径")
    parser.add_argument("--state", required=True, help="状态文件输出路径")
    args = parser.parse_args()

    state = WorkerState(Path(args.state))
    state.update(pid=os.getpid())
    stop_event = {"stop": False}

    def handle_term(signum: int, frame: Any) -> None:
        stop_event["stop"] = True
        state.update(state="stopped", message="转换已取消")
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_term)
    signal.signal(signal.SIGINT, handle_term)

    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    except Exception as exc:
        state.update(state="error", message=f"读取配置失败：{exc}")
        return 1

    base_dir = Path(config.get("base_dir", ".")).resolve()
    # 注意：ConvertStartRequest 的字段名为 path（与前端一致），source 仅为历史兼容
    source = config.get("path") or config.get("source", "")
    fmt = str(config.get("fmt", "onnx")).lower()
    if fmt not in FORMAT_INFO:
        state.update(state="error", message=f"不支持的导出格式：{fmt}")
        return 1

    # 确保 pkg_resources（setuptools）可用：ultralytics / rknn-toolkit2 内部依赖它，缺失即失败。
    # 注意：setuptools 82+ 已移除 pkg_resources，自动补装必须固定兼容版本（<=80.10.2）。
    def _ensure_pkg_resources() -> bool:
        try:
            import pkg_resources  # noqa: F401
            return True
        except ImportError:
            pass
        state.update(state="running", message="检测到缺少 pkg_resources，正在自动安装 setuptools…")
        try:
            import subprocess
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "setuptools<=80.10.2"],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except Exception:
            pass
        try:
            import pkg_resources  # noqa: F401
            return True
        except ImportError:
            return False

    def _ensure_onnx_compat() -> bool:
        """确保 onnx 版本与 rknn-toolkit2 兼容（rknn-toolkit2 依赖顶层 onnx.mapping，新版 onnx 已移除）。

        新版 onnx（1.19+）移除了顶层 mapping 属性，rknn-toolkit2 旧代码在 load_onnx 时会抛出
        AttributeError: module 'onnx' has no attribute 'mapping'。此处检测到不兼容时自动安装
        兼容版本 onnx>=1.16.1,<1.19.0（满足 rknn-toolkit2>=1.16.1 要求且保留 mapping），
        并用 os.execv 重启自身进程（PID 不变，服务端 Popen 句柄
        与 state 文件轮询均不受影响），避免用户手动装错解释器。
        """
        import subprocess

        try:
            import onnx
        except ImportError:
            compatible, version = False, "未安装"
        else:
            compatible = hasattr(onnx, "mapping")
            version = getattr(onnx, "__version__", "未知")
        if compatible:
            return True
        if os.environ.get("VISIONLAB_ONNX_FIXED") == "1":
            # 已自动安装过一次仍不兼容：说明装到了错误解释器，避免无限重启循环，直接给出指引
            state.update(
                state="error",
                message=(
                    f"onnx {version} 与 rknn-toolkit2 不兼容（onnx 1.19+ 移除了 mapping），"
                    "自动安装 onnx>=1.16.1,<1.19.0 后仍未生效，请手动执行："
                    "python -m pip install \"onnx>=1.16.1,<1.19.0\""
                ),
            )
            return False
        state.update(
            state="running",
            message=f"检测到 onnx {version} 与 rknn-toolkit2 不兼容，正在自动安装 onnx>=1.16.1,<1.19.0…",
            progress=8,
        )
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "onnx>=1.16.1,<1.19.0"],
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        except Exception as exc:
            state.update(state="error", message=f"自动安装 onnx 兼容版本失败：{exc}")
            return False
        if result.returncode != 0:
            state.update(
                state="error",
                message=f"自动安装 onnx 兼容版本失败：{result.stderr.strip()[-300:]}",
            )
            return False
        state.update(state="running", message="onnx 兼容版本安装成功，正在重启转换进程使新版本生效…", progress=9)
        os.environ["VISIONLAB_ONNX_FIXED"] = "1"
        # execv 用同一 PID 替换当前进程映像（仅 Linux/Unix 支持，本项目部署于 Ubuntu 服务器）
        os.execv(sys.executable, [sys.executable] + sys.argv)
        return True  # 不可达，仅满足类型检查

    src_path = Path(source)
    if not src_path.is_absolute():
        src_path = (base_dir / src_path).resolve()
    if not src_path.exists() or not src_path.is_file():
        state.update(state="error", message=f"源文件不存在：{source}")
        return 1

    kind = _infer_kind(config, src_path)
    is_rec = kind == "rec"
    source_version = str(config.get("source_version") or "").strip()
    quant_req = str(config.get("quant") or "int8").strip().lower()
    if quant_req not in ("int8", "fp16", "none"):
        quant_req = "int8"

    # 仅在需要 YOLO 导出时才导入 ultralytics（rec / 已有 onnx 直转不需要）
    need_yolo = not (is_rec or src_path.suffix.lower() == ".onnx")
    if need_yolo:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            if "pkg_resources" in str(exc) or "setuptools" in str(exc):
                state.update(state="error", message="缺少 pkg_resources（setuptools），请执行：python -m pip install \"setuptools<=80.10.2\"")
            else:
                state.update(state="error", message="未安装 ultralytics，请先执行 pip install -r requirements.txt")
            return 1
    elif is_rec and fmt not in ("onnx", "rknn"):
        state.update(state="error", message="车牌识别 rec 模型仅支持转换为 onnx / rknn 格式")
        return 1
    elif src_path.suffix.lower() == ".onnx" and fmt not in ("onnx", "rknn") and is_rec:
        state.update(state="error", message="车牌识别 rec 模型仅支持转换为 onnx / rknn 格式")
        return 1

    # 自定义输出目录与名称（默认：源文件所在目录 + 源文件名）
    out_dir = Path((config.get("output_dir") or "").strip() or str(src_path.parent))
    if not out_dir.is_absolute():
        out_dir = (base_dir / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = (config.get("name") or "").strip() or src_path.stem
    # 名称不允许包含路径分隔符：仓库显示名带「任务/」前缀时，直接用作名称会把文件名
    # 当成子目录写入（或与源名拼接出 yolo-exp-001_xxx 这类错误文件名），统一清洗为单层文件名
    out_name = out_name.replace("/", "_").replace("\\", "_").strip(" .") or src_path.stem
    # RKNN 产物按量化类型隔离文件名（int8 / fp16 不共用输出文件，避免后转换的覆盖先转换的，
    # 否则 model_artifacts 记录的 sha256/size 会与实际下载文件不一致）。
    # 调用方可能已带 _int8/_fp16 后缀，先去掉，后面按实际量化类型统一追加。
    if fmt == "rknn":
        out_name = re.sub(r"_(int8|fp16)$", "", out_name)
    # 导出产物默认落在源文件目录并以源文件名命名；仅在目标位置与默认不一致时才需要移动/重命名
    need_relocate = str(out_dir) != str(src_path.parent.resolve()) or out_name != src_path.stem

    device = config.get("device", "cpu")
    # TensorRT 导出必须在 GPU 上进行，自动切换到 0 号卡
    if fmt == "engine" and str(device).lower() == "cpu":
        device = "0"

    actual_quant = ""
    out_path: Path
    meta_path: Path | None = None
    state.update(state="running", message=f"正在导出为 {fmt}…", progress=5)

    try:
        if fmt == "rknn":
            # 第零步：确保 onnx 版本与 rknn-toolkit2 兼容（不兼容时自动修复并重启自身进程）
            if not _ensure_onnx_compat():
                return 1
            # 第一步：准备 ONNX 中间文件（支持 ONNX 直入 / rec CRNN / YOLO 导出）
            imgsz = int(config.get("imgsz", 640) or 640)
            onnx_candidate = out_dir / (out_name + ".onnx")
            if src_path.suffix.lower() == ".onnx":
                state.update(state="running", message="输入已是 ONNX，跳过导出…", progress=15)
                onnx_out = src_path
            elif is_rec:
                if _onnx_matches_rec(onnx_candidate):
                    state.update(state="running", message="正在加载已有 ONNX 中间文件…", progress=15)
                    onnx_out = onnx_candidate
                else:
                    onnx_out = _export_rec_onnx(src_path, onnx_candidate, state)
            elif _onnx_matches_imgsz(onnx_candidate, imgsz):
                state.update(state="running", message="正在加载已有 ONNX 中间文件…", progress=15)
                onnx_out = onnx_candidate
            else:
                state.update(state="running", message="正在导出 ONNX 中间文件…", progress=10)
                onnx_out = Path(
                    str(YOLO(str(src_path)).export(format="onnx", imgsz=imgsz, opset=12, dynamic=False, verbose=False))
                )
            if onnx_out != onnx_candidate and need_relocate:
                # 源就在 out_dir 且同名时无需复制；否则保证中间 onnx 落在 out_dir 便于复用
                try:
                    if Path(onnx_out).resolve() != onnx_candidate.resolve():
                        shutil.copy2(onnx_out, onnx_candidate)
                        onnx_out = onnx_candidate
                except Exception:
                    pass
            state.update(state="running", message="正在加载 ONNX 模型…", progress=30)
            # 第二步：rknn-toolkit2 将 ONNX 转换为 RKNN（内部依赖 pkg_resources，先确保可用）
            if not _ensure_pkg_resources():
                state.update(state="error", message="缺少 pkg_resources（setuptools）且自动安装失败，请执行：python -m pip install \"setuptools<=80.10.2\"")
                return 1
            try:
                from rknn.api import RKNN
            except ImportError as exc:
                if "pkg_resources" in str(exc):
                    state.update(state="error", message="rknn-toolkit2 依赖 pkg_resources，请执行：python -m pip install \"setuptools<=80.10.2\"")
                else:
                    state.update(state="error", message="未安装 rknn-toolkit2，无法转换 RKNN 格式，请先 pip install rknn-toolkit2")
                return 1
            platform = str(config.get("rknn_platform") or "rk3588").strip().lower()
            if platform not in RKNN_PLATFORMS:
                state.update(state="error", message=f"不支持的 RKNN 目标平台：{platform}（允许：{', '.join(RKNN_PLATFORMS)}）")
                return 1
            prep = RKNN_PREPROCESS.get(kind, RKNN_PREPROCESS["det"])
            # 准备校准集（INT8 需要）
            calib_txt = ""
            if quant_req == "int8":
                state.update(state="running", message="正在准备 INT8 校准集…", progress=32)
                calib_txt = _prepare_calib(
                    kind, source_version, imgsz,
                    str(config.get("calibrate") or ""), base_dir, out_name, state,
                )
            if calib_txt:
                cpath = Path(calib_txt)
                if not cpath.is_absolute():
                    cpath = (base_dir / cpath).resolve()
                calib_txt = str(cpath)
            onnx_out = Path(onnx_out).resolve()
            do_quant = bool(quant_req == "int8" and calib_txt)
            if quant_req == "int8" and not calib_txt:
                state.update(state="running", message="没有可用校准集，自动回退为 FP16 构建…", progress=40)
            out: Path
            state.update(
                state="running",
                message=("正在构建 RKNN 模型（INT8 混合精度 + PC 仿真自检，首次构建可能需要数分钟）…"
                         if do_quant else "正在构建 RKNN 模型（FP16，首次构建可能需要数分钟，请耐心等待）…"),
                progress=45,
            )
            # 构建期间用后台线程平滑推进进度（45 → 80），让用户直观看到仍在进行。
            # 注意：pump 与主线程并发写 state 文件存在竞态（可能覆盖 completed），
            # 故主线程用 done 事件通知 pump 立即退出，确保 completed 为最后一次写入。
            done = threading.Event()

            def _progress_pump() -> None:
                p = 45
                while p < 80 and not done.is_set() and not stop_event["stop"]:
                    if done.wait(5):  # 主线程已完成，立即退出不再写 state
                        return
                    p += 1
                    state.update(progress=p)

            pump = threading.Thread(target=_progress_pump, daemon=True)
            pump.start()
            try:
                if do_quant:
                    out = out_dir / f"{out_name}_int8.rknn"
                    # 混合量化中间目录按进程隔离：同一模型并发发起两次转换时，
                    # 若共用 .hybrid_{out_name}，后启动的任务会删除前一个任务的
                    # 工作目录（step1 内部 os.getcwd() 抛 FileNotFoundError）并互相覆盖产物
                    hybrid_dir = out_dir / f".hybrid_{out_name}_{os.getpid()}"
                    ok, msg = _build_rknn_int8_hybrid(
                        RKNN, out, onnx_out, platform, prep, calib_txt, kind, imgsz,
                        state, hybrid_dir,
                    )
                    if ok:
                        actual_quant = "int8"
                        state.update(
                            state="running",
                            message=f"INT8 混合量化通过自检：{msg}",
                            progress=85,
                            selftest=msg,
                        )
                    else:
                        state.update(
                            state="running",
                            message=f"INT8 量化/自检未通过（{msg}），自动回退 FP16…",
                            progress=82,
                            selftest=msg,
                        )
                        do_quant = False
                if not do_quant:
                    out = out_dir / f"{out_name}_fp16.rknn"
                    state.update(state="running", message="正在构建 FP16 RKNN 模型…", progress=85)
                    _build_rknn_fp16(RKNN, out, onnx_out, platform, prep)
                    actual_quant = "fp16"
                state.update(progress=95)
            finally:
                done.set()
            out_path = out
            meta_path = _write_meta(kind, imgsz, out_path, src_path)

        elif fmt == "onnx":
            imgsz = int(config.get("imgsz", 640) or 640)
            onnx_target = out_dir / (out_name + ".onnx")
            if src_path.suffix.lower() == ".onnx":
                state.update(state="running", message="输入已是 ONNX，直接归位…", progress=40)
                if src_path.resolve() != onnx_target.resolve():
                    shutil.copy2(src_path, onnx_target)
                out_path = onnx_target
            elif is_rec:
                if onnx_target.exists() and _onnx_matches_rec(onnx_target) and not need_relocate:
                    state.update(state="running", message="复用已有 ONNX 中间文件…", progress=40)
                else:
                    out_path = _export_rec_onnx(src_path, onnx_target, state)
                out_path = onnx_target
            else:
                state.update(state="running", message="正在导出为 onnx…", progress=15)
                done = threading.Event()

                def _progress_pump_onnx() -> None:
                    p = 15
                    while p < 85 and not done.is_set() and not stop_event["stop"]:
                        if done.wait(5):
                            return
                        p += 1
                        state.update(progress=p)

                pump = threading.Thread(target=_progress_pump_onnx, daemon=True)
                pump.start()
                try:
                    exported = Path(
                        str(
                            YOLO(str(src_path)).export(
                                format="onnx",
                                imgsz=imgsz,
                                device=device,
                                verbose=False,
                            )
                        )
                    )
                finally:
                    done.set()
                if exported.resolve() != onnx_target.resolve():
                    if onnx_target.exists():
                        onnx_target.unlink()
                    shutil.move(str(exported), str(onnx_target))
                out_path = onnx_target
            state.update(progress=95)
            meta_path = _write_meta(kind, imgsz, out_path, src_path)

        else:
            # NCNN 首次导出需下载 pnnx 工具链、OpenVINO 转换耗时，过程无反馈容易误以为卡死。
            # 提示可能耗时，并用后台线程平滑推进进度（15 → 85）。
            # pump 与主线程并发写 state 存在竞态（可能覆盖 completed），故用 done 事件通知退出。
            hint = "（首次转换 NCNN 需下载 pnnx 工具链，可能需要数分钟，请耐心等待）" if fmt == "ncnn" else ""
            state.update(state="running", message=f"正在导出为 {fmt}…{hint}", progress=15)
            done = threading.Event()

            def _progress_pump() -> None:
                p = 15
                while p < 85 and not done.is_set() and not stop_event["stop"]:
                    if done.wait(5):  # 导出已完成，立即退出不再写 state
                        return
                    p += 1
                    state.update(progress=p)

            pump = threading.Thread(target=_progress_pump, daemon=True)
            pump.start()
            try:
                out_path = Path(
                    str(
                        YOLO(str(src_path)).export(
                            format=fmt,
                            imgsz=config.get("imgsz", 640),
                            device=device,
                            verbose=False,
                        )
                    )
                )
            finally:
                done.set()
            state.update(progress=95)
            # 自定义输出目录/名称：导出产物默认在源文件目录（以源文件名命名），
            # 目标位置不同或名称不同时移动/重命名到目标位置（目录型保留 _openvino_model 等后缀）
            if need_relocate:
                if out_path.is_dir():
                    dest = out_dir / (out_name + out_path.name[len(src_path.stem):])
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.move(str(out_path), str(dest))
                else:
                    dest = out_dir / (out_name + out_path.suffix)
                    if dest.exists():
                        dest.unlink()
                    shutil.move(str(out_path), str(dest))
                out_path = dest
        if stop_event["stop"]:
            state.update(state="stopped", message="转换已停止")
            return 0
        out = Path(str(out_path))
        try:
            rel = str(out.relative_to(base_dir)).replace("\\", "/")
        except ValueError:
            rel = str(out)
        meta_rel = ""
        if meta_path is not None and meta_path.exists():
            try:
                meta_rel = str(meta_path.relative_to(base_dir)).replace("\\", "/")
            except ValueError:
                meta_rel = str(meta_path)

        # 登记产物（配置了训练源版本时）
        artifact_info: dict[str, Any] = {}
        if source_version:
            try:
                from . import label_store as store

                platform = str(config.get("rknn_platform") or "rk3588").strip().lower() if fmt == "rknn" else "generic"
                quant_tag = actual_quant if fmt == "rknn" else ""
                art = store.register_artifact(
                    source_version=source_version,
                    kind=kind,
                    format=fmt,
                    platform=platform,
                    quant=quant_tag,
                    path=str(out),
                    meta_path=str(meta_path) if meta_path and meta_path.exists() else "",
                    sha256=_sha256(out) if out.is_file() else "",
                    size=out.stat().st_size if out.is_file() else 0,
                )
                artifact_info = {
                    "id": art["id"],
                    "platform": art["platform"],
                    "format": art["format"],
                    "quant": art["quant"],
                    "sha256": art["sha256"],
                    "size": art["size"],
                }
                state.update(state="running", message=f"已登记产物：{art['format']}/{art['platform']}/{art['quant'] or '-'}", progress=98)
            except Exception as reg_exc:
                print(f"登记产物失败: {reg_exc}", file=sys.stderr)

        state.update(
            state="completed",
            progress=100.0,
            output=rel,
            meta=meta_rel,
            meta_path=meta_rel,
            kind=kind,
            format=fmt,
            platform=artifact_info.get("platform") or (str(config.get("rknn_platform") or "rk3588").lower() if fmt == "rknn" else "generic"),
            quant=actual_quant if fmt == "rknn" else "",
            artifact=artifact_info or None,
            message="转换完成",
        )
    except Exception as exc:
        detail = traceback.format_exc()
        state.update(state="error", message=f"转换失败：{exc}", detail=detail[-2000:])
        print(detail, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
