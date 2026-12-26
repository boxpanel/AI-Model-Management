# -*- coding: utf-8 -*-
"""一键发布内置模型与现成边缘产物（rknn / onnx）。

用途：刚部署好的云端服务还没有激活模型时，把项目自带的 3 个基础权重
（yolo26s.pt / yolo26s-plate-detect.pt / plate_rec_color.pth）登记并激活，
并把已经生成好的 RKNN/ONNX 产物（连同 meta.json）登记到 model_artifacts，
盒子新代码即可在 60 秒内自动拉取热加载。

用法（在项目根目录执行，服务运行中也可执行，latest 缓存 3 秒后自动生效）：
    python -m server.publish_models --rknn-dir /path/to/models/rknn
    python -m server.publish_models --rknn-dir /path/to/models/rknn --platform rk3568 --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from . import label_rules as rules
from . import label_store as store

BASE_DIR = Path(__file__).resolve().parent.parent

# (version, kind, 默认权重文件名, 默认指标)
SOURCES = [
    ("det-yolo26s-640.pt", "det", "yolo26s.pt", {"imgsz": 640}),
    ("pdet-yolo26s-plate-detect.pt", "pdet", "yolo26s-plate-detect.pt", {"imgsz": 640}),
    ("rec-plate_rec_color", "rec", "plate_rec_color.pth", {}),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fallback_meta(kind: str, imgsz: int = 640) -> dict:
    if kind == "rec":
        return {
            "input": [1, 3, rules.INPUT_H, rules.INPUT_W],
            "mean": rules.MEAN,
            "std": rules.STD,
            "mean_255": 149.94,
            "std_255": 49.215,
            "chars": len(rules.PLATE_CHARS),
            "colors": len(rules.COLORS),
        }
    names = [c["name"] for c in store.list_det_classes(kind)]
    return {
        "imgsz": int(imgsz),
        "opset": 12,
        "num_classes": len(names),
        "names": {str(i): n for i, n in enumerate(names)},
    }


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    shutil.copy2(src, dst)


def _publish_source(version: str, kind: str, src: Path, metrics: dict, activate: bool,
                    dry_run: bool) -> bool:
    if not src.is_file():
        print(f"[跳过] 源权重不存在：{src}")
        return False
    dst = store.MODELS_DIR / src.name
    if not dry_run:
        if kind == "rec":
            dst = store.MODELS_DIR / f"{version}.pth"
        elif kind in ("det", "pdet"):
            dst = store.MODELS_DIR / version
        _copy(src, dst)
        existing = store.get_model(version)
        if existing:
            if activate:
                store.activate_model(version)
        else:
            store.register_model(version, kind, str(dst), metrics, _sha256(dst), active=activate)
            if activate:
                store.activate_model(version)
        print(f"[源模型] {kind}: {version} -> {dst.name} sha={_sha256(dst)[:12]}")
    else:
        print(f"[试运行] 源模型 {kind}: {version} <- {src}")
    return True


def _publish_artifact(source_version: str, kind: str, fmt: str, platform: str, quant: str,
                      model_file: Path, meta_file: Path | None, imgsz: int,
                      dry_run: bool) -> bool:
    if not model_file.is_file():
        print(f"[跳过] 产物文件不存在：{model_file}")
        return False
    if dry_run:
        print(f"[试运行] 产物 {kind}/{fmt}/{platform}/{quant or '-'} <- {model_file.name}")
        return True
    art_dir = store.MODELS_DIR / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    dst = art_dir / model_file.name
    _copy(model_file, dst)
    # meta 与产物同名落盘（每个产物一份，便于 /meta 接口与客户端下载）
    meta_dst = art_dir / f"{dst.stem}.meta.json"
    if meta_file is not None and meta_file.is_file():
        _copy(meta_file, meta_dst)
    else:
        meta_dst.write_text(json.dumps(_fallback_meta(kind, imgsz), ensure_ascii=False, indent=2),
                            encoding="utf-8")
    art = store.register_artifact(
        source_version=source_version,
        kind=kind,
        format=fmt,
        platform=platform,
        quant=quant,
        path=str(dst),
        meta_path=str(meta_dst),
    )
    head = dst.read_bytes()[:4]
    print(f"[产物] {kind}/{fmt}/{platform}/{quant or '-'} id={art['id']} "
          f"size={art['size']} sha={art['sha256'][:12]} head={head!r} meta={meta_dst.name}")
    return True


def _publish_rknn_quants(source_version: str, kind: str, stem: str, platform: str,
                         meta_base: Path, imgsz: int, rknn_dir: Path,
                         dry_run: bool) -> bool:
    """发布带量化后缀的 RKNN 产物（优先 fp16/int8 两个文件，兼容旧命名 {stem}_{platform}.rknn）。"""
    published = False
    for quant in ("fp16", "int8"):
        cand = rknn_dir / f"{stem}_{platform}_{quant}.rknn"
        if not cand.is_file():
            continue
        q_meta = rknn_dir / f"{cand.stem}.meta.json"
        meta = q_meta if q_meta.is_file() else meta_base
        published = _publish_artifact(source_version, kind, "rknn", platform, quant,
                                      cand, meta, imgsz, dry_run) or published
    if not published:
        legacy = rknn_dir / f"{stem}_{platform}.rknn"
        if legacy.is_file():
            published = _publish_artifact(source_version, kind, "rknn", platform, "int8",
                                          legacy, meta_base, imgsz, dry_run)
    return published


def main() -> int:
    parser = argparse.ArgumentParser(description="登记并发布内置源模型与现成 rknn/onnx 产物")
    parser.add_argument("--weights-dir", default=str(BASE_DIR / "models"), help="源权重目录（yolo26s.pt 等）")
    parser.add_argument("--rknn-dir", default=str(BASE_DIR / "models" / "rknn"), help="现成 rknn/onnx 产物目录")
    parser.add_argument("--platform", default="rk3568", help="RKNN 产物目标平台，默认 rk3568")
    parser.add_argument("--no-activate", action="store_true", help="只登记源模型，不切换为当前激活版本")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的操作，不写库/不复制文件")
    args = parser.parse_args()

    weights_dir = Path(args.weights_dir).expanduser().resolve()
    rknn_dir = Path(args.rknn_dir).expanduser().resolve()
    platform = args.platform.strip().lower()
    if platform not in store.RKNN_PLATFORMS:
        print(f"不支持的平台：{platform}（允许：{', '.join(store.RKNN_PLATFORMS)}）")
        return 1
    activate = not args.no_activate
    if not args.dry_run:
        store.init_db()
        store.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    versions: dict[str, str] = {}
    for version, kind, filename, metrics in SOURCES:
        ok = _publish_source(version, kind, weights_dir / filename, metrics, activate, args.dry_run)
        if ok:
            versions[kind] = version

    if rknn_dir.is_dir():
        # det / pdet：RKNN(平台) + 通用 ONNX；meta 共用同目录下的 <stem>.meta.json
        specs = [
            ("det", "yolo26s_640", 640),
            ("pdet", "plate_pose_640", 640),
        ]
        for kind, stem, imgsz in specs:
            src_ver = versions.get(kind) or next((v for v, k, _, _ in SOURCES if k == kind), "")
            meta_file = rknn_dir / f"{stem}.meta.json"
            _publish_rknn_quants(src_ver, kind, stem, platform, meta_file, imgsz,
                                 rknn_dir, args.dry_run)
            _publish_artifact(src_ver, kind, "onnx", "generic", "",
                              rknn_dir / f"{stem}.onnx", meta_file, imgsz, args.dry_run)
        # rec：优先 RKNN，没有则只发布 ONNX 兜底
        rec_ver = versions.get("rec") or next((v for v, k, _, _ in SOURCES if k == "rec"), "")
        rec_meta = rknn_dir / "plate_rec.meta.json"
        if not _publish_rknn_quants(rec_ver, "rec", "plate_rec", platform, rec_meta,
                                    rules.INPUT_H, rknn_dir, args.dry_run):
            print(f"[提示] 未找到 plate_rec_{platform}*.rknn，RKNN 设备的车牌识别暂用 ONNX 兜底")
        _publish_artifact(rec_ver, "rec", "onnx", "generic", "",
                          rknn_dir / "plate_rec.onnx", rec_meta, rules.INPUT_H, args.dry_run)
    else:
        print(f"[跳过] 产物目录不存在：{rknn_dir}（可用 --rknn-dir 指定现成 rknn/onnx 目录）")

    if not args.dry_run:
        print("当前激活源模型：", [(m["version"], m["kind"]) for m in store.list_models() if m["active"]])
        print("已登记产物：", [(a["kind"], a["format"], a["platform"], a["quant"]) for a in store.list_artifacts()])
        print("完成。盒子下次拉取 /api/label/models/latest 即可拿到匹配产物。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
