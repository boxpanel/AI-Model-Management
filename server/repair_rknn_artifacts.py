# -*- coding: utf-8 -*-
"""修复云端 RKNN 产物记录与文件不一致，并补齐 fp16 产物。

背景（旧版本转换/发布遗留问题）：
1. convert_worker 输出名不含量化后缀，int8/fp16 写入同一个 .rknn 文件互相覆盖，
   导致 model_artifacts 记录的 sha256/size 与实际下载文件不一致；
2. 旧 INT8 构建把 YOLO 输出层（bbox 坐标与类别置信度混在同一张量）整层量化，
   置信度被压成 0，检测/车牌检测在板端输出 0 框；
3. pdet 缺少 fp16 产物。

默认执行内容：
- 删除 det/pdet 的旧 INT8 RKNN 产物记录（不再下发未验证的输出层量化模型，
  latest 收到 quant=int8 请求且无 int8 时会回退到 fp16）；
- 把现有的 fp16 产物统一迁到带量化后缀的文件名（{base}_{platform}_fp16.rknn / .meta.json）
  并更新数据库路径；文件缺失/损坏/冲突时重新转换；
- 对 det/pdet/rec 确保存在可用的 fp16 RKNN 产物（缺失则用新版 convert_worker 转换）；
- 校验所有 model_artifacts 的文件存在、sha256/size 与数据库一致、不共用文件路径。

可选：
    --republish-int8  删除旧 INT8 记录后用新版代码重新转换 det/pdet 的 INT8
                      （hybrid 量化显式把 output0/chars/color 输出层保留 float16，
                      并用 PC 仿真器推理自检；自检未通过/构建失败会自动回退 fp16，
                      不会登记无效 int8）
    --dry-run         只打印计划，不改数据库、不转换
    --platform        目标平台，默认 rk3568
    --timeout         单个转换任务等待超时秒数，默认 1800

用法（在服务器项目根目录执行）：
    PYTHONPATH=. venv/bin/python -m server.repair_rknn_artifacts --platform rk3568
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path

from . import label_rules as rules
from . import label_store as store
from .models_convert import ConvertManager
from .schemas import ConvertStartRequest

BASE_DIR = Path(__file__).resolve().parent.parent
KINDS = ("det", "pdet", "rec")
# det/pdet 的 YOLO 输出层包含 bbox+置信度，旧 INT8 记录默认清理
INT8_DROP_KINDS = ("det", "pdet")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_ok(art: dict) -> tuple[bool, str]:
    p = Path(str(art.get("path") or ""))
    if not p.is_file():
        return False, f"文件不存在：{p}"
    size = p.stat().st_size
    if int(art.get("size") or 0) and size != int(art["size"]):
        return False, f"大小不一致：记录 {art['size']} / 实际 {size}"
    sha = _sha256(p)
    if art.get("sha256") and sha != art["sha256"]:
        return False, f"sha256 不一致：记录 {str(art['sha256'])[:12]} / 实际 {sha[:12]}"
    return True, f"ok sha={sha[:12]} size={size}"


def _artifact_label(art: dict) -> str:
    return f"#{art.get('id')} {art.get('kind')}/{art.get('format')}/{art.get('platform')}/{art.get('quant') or '-'}"


def _convert(converter: ConvertManager, kind: str, version: str, src: Path,
             platform: str, quant: str, imgsz: int, timeout: float) -> tuple[bool, dict]:
    """启动转换子进程并等待完成；返回 (是否完成, 最终状态)。"""
    if not src.is_file():
        print(f"  [跳过] 源文件不存在：{src}")
        return False, {}
    out_name = f"{src.stem}_{platform}" if platform else src.stem
    req = ConvertStartRequest(
        path=str(src),
        fmt="rknn",
        imgsz=int(imgsz or 640),
        device="cpu",
        rknn_platform=platform,
        quant=quant,
        calibrate="",
        kind=kind,
        source_version=version,
        name=out_name,
        output_dir=str(store.MODELS_DIR),
    )
    print(f"  开始转换：{kind} rknn/{platform}/{quant} <- {src}（imgsz={imgsz}）")
    job = converter.start(req)
    jid = str(job.get("job_id") or "")
    deadline = time.time() + float(timeout)
    last_msg = ""
    while time.time() < deadline:
        st = converter.status(jid)
        state = str(st.get("state") or "")
        msg = str(st.get("message") or "")
        if msg and msg != last_msg:
            print(f"    [{state}] {msg}")
            last_msg = msg
        if state == "completed":
            selftest = str(st.get("selftest") or "").strip()
            extra = f" selftest={selftest}" if selftest else ""
            print(f"  转换完成：output={st.get('output')} quant={st.get('quant')}{extra} local_job={jid}")
            return True, st
        if state in ("error", "stopped"):
            print(f"  转换失败：{msg}")
            detail = str(st.get("detail") or "").strip()
            if detail:
                print(detail[-1000:])
            return False, st
        time.sleep(2.0)
    print(f"  转换超时（>{timeout}s），job={jid}")
    return False, {}


def _migrate_fp16_path(art: dict, platform: str, dry_run: bool) -> dict | None:
    """把有效的 fp16 产物迁到带量化后缀的规范文件名，并更新数据库路径。"""
    old_path = Path(str(art.get("path") or ""))
    old_stem = old_path.stem
    for suffix in (f"_{platform}_fp16", f"_{platform}", "_fp16"):
        if old_stem.endswith(suffix):
            old_stem = old_stem[: -len(suffix)]
            break
    dest = old_path.parent / f"{old_stem}_{platform}_fp16.rknn"
    old_meta = Path(str(art.get("meta_path") or "")) if art.get("meta_path") else None
    if (old_meta is None or not old_meta.is_file()) and old_path.with_suffix(".meta.json").is_file():
        # 数据库未记录 meta_path 时按同名规则兜底查找
        old_meta = old_path.with_suffix(".meta.json")
    dest_meta = dest.with_suffix(".meta.json")
    if old_path.resolve() == dest.resolve() and (not old_meta or old_meta.resolve() == dest_meta.resolve()):
        return art
    print(f"  迁移 {_artifact_label(art)}：{old_path.name} -> {dest.name}")
    if dry_run:
        return art
    if dest.exists() and dest.resolve() != old_path.resolve():
        print(f"    目标已存在，改为重新转换：{dest.name}")
        return None
    if old_path.resolve() != dest.resolve():
        old_path.replace(dest)
    new_meta = ""
    if old_meta is not None and old_meta.is_file():
        if old_meta.resolve() != dest_meta.resolve():
            if dest_meta.exists():
                dest_meta.unlink()
            old_meta.replace(dest_meta)
        new_meta = str(dest_meta)
    elif dest_meta.is_file():
        new_meta = str(dest_meta)
    updated = store.register_artifact(
        source_version=str(art.get("source_version") or ""),
        kind=str(art.get("kind") or ""),
        format="rknn",
        platform=platform,
        quant="fp16",
        path=str(dest),
        meta_path=new_meta,
    )
    ok, reason = _file_ok(updated)
    print(f"    已更新记录 {_artifact_label(updated)}：{reason}")
    if not new_meta:
        print("    [警告] 未找到配套 meta 文件，客户端 meta 可能回退到类别表")
    return updated if ok else None


def _ensure_artifact(converter: ConvertManager, kind: str, active: dict, platform: str,
                     quant: str, timeout: float, dry_run: bool) -> dict | None:
    version = str(active.get("version") or "")
    src = Path(str(active.get("path") or ""))
    try:
        imgsz = int((active.get("metrics") or {}).get("imgsz") or (rules.INPUT_H if kind == "rec" else 640))
    except (TypeError, ValueError):
        imgsz = rules.INPUT_H if kind == "rec" else 640
    if kind == "rec":
        imgsz = rules.INPUT_H
    if dry_run:
        print(f"  [试运行] 将转换 {kind} rknn/{platform}/{quant}")
        return None
    _convert(converter, kind, version, src, platform, quant, imgsz, timeout)
    return store.find_artifact(version, kind, "rknn", platform=platform, quant=quant)


def repair(platform: str, republish_int8: bool, timeout: float, dry_run: bool) -> int:
    store.init_db()
    if not dry_run:
        store.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    converter = ConvertManager(BASE_DIR)

    print(f"===== 修复前产物列表（platform={platform}） =====")
    all_before = store.list_artifacts(format="rknn")
    for a in all_before:
        ok, reason = _file_ok(a)
        print(f"  {_artifact_label(a)} size={a.get('size')} sha={str(a.get('sha256') or '')[:12]} "
              f"path={a.get('path')} [{reason if ok else '异常：' + reason}]")

    # 1) 清理 det/pdet 旧 INT8 记录（保留文件但不再登记下发）
    print("\n===== 清理旧 INT8 记录 =====")
    for a in list(all_before):
        if a.get("kind") in INT8_DROP_KINDS and a.get("platform") == platform and a.get("quant") == "int8":
            print(f"  删除 {_artifact_label(a)}（旧输出层量化，path={a.get('path')}）")
            if not dry_run:
                store.delete_artifact(int(a["id"]))

    # 2) 逐个类型修复
    for kind in KINDS:
        # 按目标平台取路由到的激活源模型（平台专用 > 通用）
        active = store.latest_model(kind, platform=platform)
        if not active:
            print(f"\n[{kind}] 没有激活源模型，跳过")
            continue
        version = str(active.get("version") or "")
        print(f"\n[{kind}] 激活源版本={version} path={active.get('path')}")
        arts = [
            a for a in store.list_artifacts(kind=kind, source_version=version, format="rknn")
            if a.get("platform") == platform
        ]
        # 先检查 fp16
        fp16 = next((a for a in arts if a.get("quant") == "fp16"), None)
        fp16_valid = False
        if fp16:
            ok, reason = _file_ok(fp16)
            print(f"  现有 fp16 {_artifact_label(fp16)}：{reason}")
            if ok:
                if not dry_run:
                    migrated = _migrate_fp16_path(fp16, platform, dry_run=False)
                    fp16_valid = bool(migrated)
                else:
                    _migrate_fp16_path(fp16, platform, dry_run=True)
                    fp16_valid = True
            else:
                print(f"  fp16 异常，删除后重新转换：{reason}")
                if not dry_run:
                    store.delete_artifact(int(fp16["id"]))
        if not fp16_valid:
            print(f"  缺少可用 fp16，开始转换…")
            new_fp16 = _ensure_artifact(converter, kind, active, platform, "fp16", timeout, dry_run)
            if new_fp16:
                ok, reason = _file_ok(new_fp16)
                print(f"  新 fp16：{_artifact_label(new_fp16)} {reason}")
                fp16_valid = ok
            elif not dry_run:
                print("  [错误] fp16 产物仍不可用")

        # 可选：重新发布 det/pdet int8（显式 hybrid 输出层 float16 + PC 仿真器自检）
        if republish_int8 and kind in INT8_DROP_KINDS:
            print("  重新转换 INT8（输出层 float16 混合精度 + 自检）…")
            new_int8 = _ensure_artifact(converter, kind, active, platform, "int8", timeout, dry_run)
            if new_int8 and new_int8.get("quant") == "int8":
                ok, reason = _file_ok(new_int8)
                print(f"  新 int8：{_artifact_label(new_int8)} {reason}")
            elif not dry_run:
                print("  未登记 int8（自检未通过或转换失败，已回退 fp16）；quant=int8 请求会回退到 fp16")

    if dry_run:
        print("\n试运行结束（未修改数据库/未转换）。去掉 --dry-run 后执行实际修复。")
        return 0

    # 3) 最终一致性校验
    print("\n===== 最终一致性校验 =====")
    all_after = store.list_artifacts()
    paths: dict[str, list[dict]] = {}
    bad = 0
    for a in all_after:
        ok, reason = _file_ok(a)
        if a.get("format") == "rknn":
            print(f"  {_artifact_label(a)} path={Path(str(a.get('path') or '')).name} [{reason}]")
            if not ok:
                bad += 1
            key = str(Path(str(a.get("path") or "")).resolve())
            paths.setdefault(key, []).append(a)
    for key, rows in paths.items():
        if len(rows) > 1:
            bad += len(rows)
            print(f"  [冲突] 多个产物共用同一文件 {Path(key).name}: "
                  f"{', '.join(_artifact_label(r) for r in rows)}")

    # 4) 展示 latest 选择结果
    print("\n===== latest 选择结果（rknn） =====")
    for kind in KINDS:
        active = store.latest_model(kind, platform=platform)
        if not active:
            continue
        version = str(active.get("version") or "")
        for q in ("", "fp16", "int8"):
            art = store.find_artifact(version, kind, "rknn", platform=platform, quant=q or None)
            if art:
                ok, reason = _file_ok(art)
                print(f"  kind={kind} quant={q or '(空)'} -> {_artifact_label(art)} "
                      f"quant={art.get('quant')} {reason}")
            else:
                print(f"  kind={kind} quant={q or '(空)'} -> 无匹配产物")

    if bad:
        print(f"\n存在 {bad} 处文件/记录不一致或路径冲突，请检查上面的输出")
        return 1
    print("\n修复完成：所有 RKNN 产物记录与文件一致。")
    print("提示：latest 接口有数秒缓存，等待约 3 秒或重启 visionlab 服务即可生效。")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="修复 RKNN 产物记录/文件不一致并补齐 fp16 产物")
    parser.add_argument("--platform", default="rk3568", help="RKNN 目标平台，默认 rk3568")
    parser.add_argument("--republish-int8", action="store_true",
                        help="删除旧 INT8 记录后用新版混合精度重新转换 det/pdet 的 INT8 产物")
    parser.add_argument("--timeout", type=float, default=1800.0, help="单个转换任务超时秒数，默认 1800")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不改数据库、不转换")
    args = parser.parse_args()
    platform = args.platform.strip().lower()
    if platform not in store.RKNN_PLATFORMS:
        print(f"不支持的平台：{platform}（允许：{', '.join(store.RKNN_PLATFORMS)}）")
        return 1
    return repair(platform, args.republish_int8, args.timeout, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
