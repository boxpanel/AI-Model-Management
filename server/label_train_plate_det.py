# -*- coding: utf-8 -*-
"""车牌检测模型（YOLO-pose）微调：基于服务端基座权重
（默认 models/yolo26n-plate-detect.pt）继续训练。

由云端服务以子进程方式启动：python -m cloud.train_plate_det --job <job_id>
标注格式：每个车牌一个条目，cls 为 single / double，bbox 为归一化
[x, y, w, h]，quad 为 4 个归一化角点（左上、右上、右下、左下）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2

from . import label_rules as rules, label_store as store

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASE_WEIGHTS = BASE_DIR / "models" / "yolo26n-plate-detect.pt"
LEGACY_BASE_WEIGHTS = BASE_DIR / "models" / "yolo26s-plate-detect.pt"


def _log(jid: int, lines: list[str], msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    lines.append(line)
    del lines[:-200]
    try:
        store.update_job(jid, log="\n".join(lines))
    except Exception:
        pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _plate_classes() -> list[str]:
    """车牌检测类别顺序必须与基座权重的标签一致，取 pdet 类别表；表为空时回退内置值。"""
    names = [c["name"] for c in store.list_det_classes("pdet")]
    return names or list(rules.PLATE_DET_CLASSES)


def _valid_boxes(sample: dict, classes: list[str]) -> list[dict]:
    """读取并校验车牌标注（框 + 4 角点），坐标裁剪到 [0, 1] 且去掉过小框。"""
    raw = sample.get("boxes")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw else []
        except ValueError:
            raw = []
    if not isinstance(raw, list):
        return []
    out: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        cls = str(item.get("cls") or "").strip()
        bbox = item.get("bbox")
        if cls not in classes or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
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
                        max(0.0, min(float(p[0]), 1.0)),
                        max(0.0, min(float(p[1]), 1.0)),
                    ])
            except (TypeError, ValueError):
                pts = []
        if len(pts) != 4:
            pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        out.append({"cls": cls, "bbox": [x, y, w, h], "quad": pts})
    return out


def _write_dataset(train_items: list[dict], val_items: list[dict],
                   jid: int, lines: list[str], classes: list[str]) -> tuple[Path, Path]:
    ds_dir = store.DATA_DIR / "datasets" / f"pdet_{jid}"
    for split in ("train", "val"):
        (ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def fill(split: str, subset: list[dict]) -> None:
        for item in subset:
            img_path = Path(item["image_path"])
            img = cv2.imread(str(img_path))
            if img is None:
                _log(jid, lines, f"跳过无法读取的图片：{img_path.name}")
                continue
            sid = item["id"]
            shutil.copy2(img_path, ds_dir / "images" / split / f"{sid}.jpg")
            lines_txt: list[str] = []
            for box in _valid_boxes(item, classes):
                idx = classes.index(box["cls"])
                x, y, w, h = box["bbox"]
                cx, cy = x + w / 2.0, y + h / 2.0
                parts = [f"{idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"]
                for px, py in box["quad"]:
                    parts.append(f"{px:.6f} {py:.6f} 2")
                lines_txt.append(" ".join(parts))
            (ds_dir / "labels" / split / f"{sid}.txt").write_text(
                "\n".join(lines_txt), encoding="utf-8"
            )

    fill("train", train_items)
    if val_items:
        fill("val", val_items)
    else:
        # 没有独立验证集时用训练集充当 val，保证 YOLO 校验流程可运行
        fill("val", train_items)

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(classes))
    yaml_text = (
        f"path: {ds_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"kpt_shape: [4, 3]\n"
        f"flip_idx: [1, 0, 3, 2]\n"
        f"names:\n{names}\n"
    )
    yaml_path = ds_dir / "data.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return ds_dir, yaml_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=int, required=True)
    args = parser.parse_args()
    jid = args.job
    job = store.get_job(jid)
    if not job:
        print(f"job {jid} not found", flush=True)
        return 1

    lines: list[str] = []
    store.update_job(jid, status="running", started_at=time.time())
    ds_dir: Path | None = None
    run_dir: Path | None = None
    try:
        import torch
        from ultralytics import YOLO

        params = job.get("params") or {}
        epochs = max(1, int(params.get("epochs", 20)))
        lr = float(params.get("lr", 1e-3))
        batch_size = max(1, int(params.get("batch_size", 8)))
        imgsz = max(320, int(params.get("imgsz", 640)))
        val_ratio = max(0.0, min(float(params.get("val_ratio", 0.15)), 0.5))
        seed = int(params.get("seed", 42))
        version_req = str(params.get("version") or "").strip()
        base_weights = str(params.get("base_weights") or "").strip()

        random.seed(seed)
        # 训练设备：页面勾选的 auto（自动选卡）/ cpu / 单卡 "0" / 多卡 "0,1"；多卡训练时验证用首张卡
        device_param = str(params.get("device") or "auto").strip().lower()
        if device_param == "cpu" or not torch.cuda.is_available():
            device = val_device = "cpu"
        elif device_param in ("", "auto"):
            device = val_device = 0
        else:
            ids = [int(x) for x in device_param.split(",") if x.strip().isdigit()]
            ids = [i for i in ids if 0 <= i < torch.cuda.device_count()]
            device = (ids[0] if len(ids) == 1 else ",".join(map(str, ids))) if ids else 0
            val_device = ids[0] if ids else 0
        country = store.normalize_country(job.get("country"))
        _log(jid, lines,
             f"任务 #{jid} 开始（车牌检测 pose）：国家={country} epochs={epochs} lr={lr} batch={batch_size} "
             f"imgsz={imgsz} device={device}")

        classes = _plate_classes()
        _log(jid, lines, f"类别：{classes}")

        raw = store.labeled_samples(kind="pdet", country=country)
        items: list[dict] = []
        skipped = 0
        for item in raw:
            if not Path(item["image_path"]).exists():
                skipped += 1
                continue
            if not _valid_boxes(item, classes):
                skipped += 1
                continue
            items.append(item)
        if len(items) < 2:
            raise RuntimeError(f"可用标注样本不足（{len(items)} 条）")
        random.shuffle(items)

        val_n = int(round(len(items) * val_ratio)) if val_ratio > 0 else 0
        if len(items) >= 5 and val_n >= 1:
            val_n = max(1, min(val_n, len(items) - 1))
            val_items = items[:val_n]
            train_items = items[val_n:]
        else:
            val_items = []
            train_items = items
        has_val = bool(val_items)
        _log(jid, lines,
             f"样本：总计 {len(items)}（跳过 {skipped}），训练 {len(train_items)}，验证 {len(val_items)}")

        base_path = Path(base_weights) if base_weights else DEFAULT_BASE_WEIGHTS
        if not base_path.is_absolute():
            base_path = BASE_DIR / base_path
        if not base_path.exists() and base_path == DEFAULT_BASE_WEIGHTS:
            base_path = LEGACY_BASE_WEIGHTS
        if not base_path.exists():
            raise RuntimeError(f"基础权重不存在：{base_path}")
        _log(jid, lines, f"加载基础权重 {base_path.name}")

        ds_dir, yaml_path = _write_dataset(train_items, val_items, jid, lines, classes)
        run_dir = store.DATA_DIR / "runs" / f"pdet_{jid}"

        model = YOLO(str(base_path))
        model.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            lr0=lr,
            seed=seed,
            device=device,
            project=str(run_dir.parent),
            name=run_dir.name,
            exist_ok=True,
            workers=0,
            verbose=False,
            plots=False,
            val=True,
        )
        weights_dir = run_dir / "weights"
        best = weights_dir / "best.pt"
        if not best.exists():
            best = weights_dir / "last.pt"
        if not best.exists():
            raise RuntimeError("训练完成但未找到权重文件（best.pt / last.pt）")

        val_map50 = 0.0
        val_map = 0.0
        val_pose_map50 = 0.0
        val_ok = False
        try:
            val_model = YOLO(str(best))
            vm = val_model.val(
                data=str(yaml_path), split="val", imgsz=imgsz, batch=batch_size,
                device=val_device, workers=0, verbose=False, plots=False,
            )
            box = getattr(vm, "box", None)
            if box is not None:
                val_map50 = float(getattr(box, "map50", 0.0))
                val_map = float(getattr(box, "map", 0.0))
                val_ok = True
            pose = getattr(vm, "pose", None)
            if pose is not None:
                val_pose_map50 = float(getattr(pose, "map50", 0.0))
        except Exception as exc:
            _log(jid, lines, f"验证集评估失败：{exc}")

        # 与当前激活中的旧模型在同一验证集上对比，判断是否真的更优
        base_model = store.latest_model(kind="pdet")
        base_version = base_model["version"] if base_model else ""
        base_map50 = None
        base_map = None
        base_pose_map50 = None
        if base_model and has_val:
            try:
                old_path = Path(base_model["path"])
                if old_path.exists():
                    old_val_model = YOLO(str(old_path))
                    bvm = old_val_model.val(
                        data=str(yaml_path), split="val", imgsz=imgsz, batch=batch_size,
                        device=val_device, workers=0, verbose=False, plots=False,
                    )
                    box = getattr(bvm, "box", None)
                    if box is not None:
                        base_map50 = float(getattr(box, "map50", 0.0))
                        base_map = float(getattr(box, "map", 0.0))
                    bpose = getattr(bvm, "pose", None)
                    if bpose is not None:
                        base_pose_map50 = float(getattr(bpose, "map50", 0.0))
            except Exception as exc:
                _log(jid, lines, f"旧模型对比评估失败：{exc}")

        metrics = {
            "samples": len(items),
            "train": len(train_items),
            "val": len(val_items),
            "val_is_train": not has_val,
            "val_map50": round(val_map50, 4),
            "val_map": round(val_map, 4),
            "val_pose_map50": round(val_pose_map50, 4),
            "epochs": epochs,
            "imgsz": imgsz,
            "base_version": base_version,
        }
        if base_map50 is not None:
            metrics["base_val_map50"] = round(base_map50, 4)
            metrics["base_val_map"] = round(base_map or 0.0, 4)
            metrics["delta_val_map50"] = round(val_map50 - base_map50, 4)
            metrics["delta_val_map"] = round(val_map - (base_map or 0.0), 4)
            if base_pose_map50 is not None:
                metrics["base_val_pose_map50"] = round(base_pose_map50, 4)
                metrics["delta_val_pose_map50"] = round(val_pose_map50 - base_pose_map50, 4)
            _log(jid, lines,
                 f"新旧对比：val_map50 新={val_map50:.4f} 旧({base_version})={base_map50:.4f} "
                 f"delta={metrics['delta_val_map50']:+.4f}")
        _log(jid, lines, "评测：" + str(metrics).replace("'", '"'))

        version = re.sub(r"[^A-Za-z0-9_.-]", "-", version_req) if version_req else ""
        if not version:
            version = "pdet-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        if not version.endswith(".pt"):
            version = version + ".pt"
        store.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = store.MODELS_DIR / version
        if out_path.exists():
            version = f"{version[:-3]}-{datetime.now().strftime('%H%M%S')}.pt"
            out_path = store.MODELS_DIR / version
        shutil.copy2(best, out_path)
        sha = _sha256(out_path)
        _log(jid, lines, f"模型已保存：{out_path} ({out_path.stat().st_size // 1024} KB) sha256={sha[:12]}")

        active = True
        if has_val and (not val_ok or val_map50 < 0.5):
            active = False
            _log(jid, lines, "验证集 mAP50 < 0.5（或评估失败），模型已注册但不自动激活，请在页面上人工确认")
        elif base_map50 is not None and val_map50 < base_map50:
            active = False
            _log(jid, lines,
                 f"验证集 mAP50 {val_map50:.4f} 低于旧模型 {base_version} 的 {base_map50:.4f}，"
                 "模型已注册但不自动激活，请在页面上人工确认")
        model_row = store.register_model(version, "pdet", str(out_path), metrics, sha, active=active)
        _log(jid, lines, f"模型版本已注册：{version} active={active}")
        try:
            from . import label_release

            rel_jobs = label_release.auto_release(version, "pdet", out_path, imgsz=imgsz)
            if rel_jobs:
                _log(jid, lines, f"已自动提交产物转换任务：{', '.join(j['job_id'] for j in rel_jobs)}")
        except Exception as exc:
            _log(jid, lines, f"自动提交产物转换失败：{exc}")
        store.update_job(jid, status="done", finished_at=time.time(),
                         model_id=model_row["id"], log="\n".join(lines))
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        lines.append(tb)
        try:
            store.update_job(jid, status="failed", finished_at=time.time(),
                             error=str(exc), log="\n".join(lines)[-8000:])
        except Exception:
            pass
        return 1
    finally:
        # 训练用的数据集副本与中间权重清理掉，只保留注册到 models/ 的最终权重
        for path in (ds_dir, run_dir):
            if path is not None:
                try:
                    shutil.rmtree(path, ignore_errors=True)
                except Exception:
                    pass


if __name__ == "__main__":
    sys.exit(main())
