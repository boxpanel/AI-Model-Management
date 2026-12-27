# -*- coding: utf-8 -*-
"""登记并切换 det 检测源模型（例如 yolo26n.pt），并可立即转换/发布 RKNN 产物。

用法（在服务器项目根目录执行）：
    PYTHONPATH=. venv/bin/python -m server.publish_det_model models/yolo26n.pt
    PYTHONPATH=. venv/bin/python -m server.publish_det_model models/yolo26n.pt --platforms rk3568,rk3566
    PYTHONPATH=. venv/bin/python -m server.publish_det_model models/yolo26n.pt --quant both
    PYTHONPATH=. venv/bin/python -m server.publish_det_model models/yolo26n.pt --imgsz 480
    PYTHONPATH=. venv/bin/python -m server.publish_det_model models/yolo26n.pt --no-convert
    PYTHONPATH=. venv/bin/python -m server.publish_det_model models/yolo26n.pt --dry-run

说明：
- 不传 --platforms：登记为通用模型，切换 det 后全局生效（桌面设备也会拿到新源权重）；
- 传 --platforms rk3568,rk3566：登记为平台专用模型，只路由给这些平台（及同代兼容平台），
  其它平台继续使用通用激活模型（例如桌面继续拿 yolo26s）。
- 默认生成/发布 RK3568 的 fp16 RKNN 产物；--quant int8 会走显式 hybrid 输出层 float16 + PC 仿真自检，
  自检未通过会自动回退 fp16 并提示。
- --no-convert 只登记并激活源模型，不立即转换；客户端请求时会由按需自动转换触发。
- 回滚到已有版本示例：
    PYTHONPATH=. venv/bin/python -c "from server import label_store as s; s.activate_model('det-yolo26s-640.pt')"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from . import label_store as store

BASE_DIR = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _default_version(src: Path, imgsz: int) -> str:
    stem = re.sub(r"[-_]\d{3,4}$", "", src.stem)
    if not stem.lower().startswith("det-"):
        stem = f"det-{stem}"
    suffix = src.suffix.lower() if src.suffix.lower() in (".pt", ".pth", ".onnx") else ".pt"
    return f"{stem}-{imgsz}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description="登记并切换 det 检测源模型，可选立即转换 RKNN 产物")
    parser.add_argument("weights", help="源权重路径，例如 models/yolo26n.pt")
    parser.add_argument("--version", default="", help="模型版本名（默认 det-yolo26n-640.pt）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸，默认 640；可设 480/416 提速")
    parser.add_argument("--platform", default="rk3568", help="RKNN 目标平台，默认 rk3568")
    parser.add_argument("--platforms", default="",
                        help="模型适用平台（逗号分隔，如 rk3568,rk3566）：只路由给这些平台；不传=通用模型")
    parser.add_argument("--quant", choices=("fp16", "int8", "both", "none"), default="fp16",
                        help="要转换的量化类型：fp16（默认）/ int8 / both / none")
    parser.add_argument("--timeout", type=float, default=1800.0, help="单个转换任务等待超时秒数")
    parser.add_argument("--no-activate", action="store_true", help="只登记源模型，不切换为 active")
    parser.add_argument("--no-convert", action="store_true", help="只登记/激活，不立即转换")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不复制/不写库/不转换")
    args = parser.parse_args()

    src = Path(args.weights).expanduser().resolve()
    if not src.is_file():
        print(f"源模型文件不存在：{src}")
        return 1
    if src.suffix.lower() not in (".pt", ".pth", ".onnx"):
        print(f"不支持的源模型格式：{src.suffix}（支持 .pt / .pth / .onnx）")
        return 1
    platform = str(args.platform or "rk3568").strip().lower()
    if platform not in store.RKNN_PLATFORMS:
        print(f"不支持的 RKNN 平台：{platform}（允许：{', '.join(store.RKNN_PLATFORMS)}）")
        return 1
    imgsz = int(args.imgsz or 640)
    if imgsz <= 0:
        print("imgsz 必须为正整数")
        return 1

    version = str(args.version or "").strip() or _default_version(src, imgsz)
    if not Path(version).suffix:
        version += src.suffix.lower()
    platforms = [
        p.strip().lower()
        for p in str(args.platforms or "").replace(" ", ",").split(",")
        if p.strip()
    ]
    bad = [p for p in platforms if p not in store.RKNN_PLATFORMS]
    if bad:
        print(f"不支持的适用平台：{', '.join(bad)}（允许：{', '.join(store.RKNN_PLATFORMS)}）")
        return 1
    platforms = list(dict.fromkeys(platforms))
    dest = store.MODELS_DIR / version
    metrics: dict = {"imgsz": imgsz}
    if platforms:
        metrics["platforms"] = platforms
    route_platform = platforms[0] if platforms else ""
    old_active = None
    if not args.dry_run:
        store.init_db()
        store.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        old_active = store.latest_model("det", platform=route_platform)
    else:
        try:
            old_active = store.latest_model("det", platform=route_platform)
        except Exception:
            old_active = None

    print(f"源模型：{src}")
    print(f"目标版本：{version}")
    print(f"目标路径：{dest}")
    print(f"适用平台：{','.join(platforms) if platforms else '通用（所有平台）'}")
    print(f"imgsz={imgsz} platform={platform} quant={args.quant} activate={not args.no_activate}")
    if old_active:
        print(f"当前 active det：{old_active.get('version')}（{old_active.get('path')}）")
    if src.suffix.lower() == ".onnx":
        print("[提示] 源模型是 ONNX；旧桌面端若请求 .pt 源权重可能不兼容，建议使用 yolo26n.pt 作为源模型")

    if args.dry_run:
        print("[试运行] 未复制文件、未登记模型、未转换")
        return 0

    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    sha = _sha256(dest)
    existing = store.get_model(version)
    if existing:
        store.update_model_metrics(version, metrics)
        print(f"[源模型] 已存在版本 {version}，已更新 metrics={metrics}（path={existing.get('path')}）")
    else:
        store.register_model(version, "det", str(dest), metrics, sha, active=False)
        print(f"[源模型] 已登记 {version} sha={sha[:12]}")
    if not args.no_activate:
        store.activate_model(version)
        scope = f"平台 {','.join(platforms)}" if platforms else "通用"
        print(f"[源模型] 已切换 active det（{scope}）-> {version}")
        if platforms:
            generic = store.latest_model("det")
            print(f"[路由] {','.join(platforms)} -> {version}；其它平台沿用通用激活模型："
                  f"{generic.get('version') if generic else '-'}")
    else:
        print(f"[源模型] 未切换 active det，仍为 {old_active.get('version') if old_active else '-'}")

    quant_list: list[str] = []
    if not args.no_convert and args.quant != "none":
        if args.quant == "both":
            quant_list = ["fp16", "int8"]
        else:
            quant_list = [args.quant]
    if quant_list:
        from .models_convert import ConvertManager
        from .repair_rknn_artifacts import _convert

        converter = ConvertManager(BASE_DIR)
        for q in quant_list:
            print(f"\n===== 开始转换 det rknn/{platform}/{q} =====")
            ok, st = _convert(converter, "det", version, dest, platform, q, imgsz, args.timeout)
            if not ok:
                print(f"[错误] 转换 {q} 失败：{st.get('message') or ''}")
                continue
            art = store.find_artifact(version, "det", "rknn", platform=platform, quant=q)
            if art and str(art.get("quant") or "").strip().lower() == q:
                msg = f"[产物] det/{platform}/{q} id={art.get('id')} size={art.get('size')} sha={str(art.get('sha256') or '')[:12]}"
                print(msg)
                meta_path = Path(str(art.get("meta_path") or ""))
                if meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        print(f"       meta={meta_path.name} imgsz={meta.get('imgsz')} num_classes={meta.get('num_classes')} names={len(meta.get('names') or {})}")
                    except Exception as exc:
                        print(f"       [警告] meta 读取失败：{exc}")
                else:
                    print(f"       [警告] 未找到 meta 文件：{meta_path}")
            elif q == "int8":
                actual = str(st.get("quant") or (art or {}).get("quant") or "")
                print(f"[提示] int8 未生成（实际产物 {actual or '未知'}，可能自检未通过已回退 fp16）；"
                      f"quant=int8 请求会回退 fp16")
            else:
                print(f"[警告] 转换完成但未找到匹配的 {q} 产物记录")
    else:
        print("\n未执行转换（--no-convert 或 --quant none）；客户端请求时会按需自动转换")

    # 最终展示：指定平台路由到的 active det + latest 产物选择结果
    active_now = store.latest_model("det", platform=route_platform)
    print(f"\n当前 active det（{','.join(platforms) if platforms else '通用'}）："
          f"{active_now.get('version') if active_now else '-'}")
    for q in ("fp16", "int8"):
        art = store.find_artifact(version, "det", "rknn", platform=platform, quant=q)
        if art and str(art.get("quant") or "").strip().lower() == q:
            print(f"latest(quant={q}) -> {store.artifact_to_model_payload(art, None).get('version')} "
                  f"size={art.get('size')} sha={str(art.get('sha256') or '')[:12]}")
        elif q == "fp16":
            print(f"latest(quant={q}) -> 暂无 {version} 的 rk3568 fp16 产物（客户端请求将触发自动转换）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
