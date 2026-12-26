# -*- coding: utf-8 -*-
"""车牌识别模型微调：基于 models/plate_rec_color.pth 继续训练（CTC + 颜色分类）。

由云端服务以子进程方式启动：python -m cloud.train --job <job_id>
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import label_rules as rules, label_store as store
from .label_plate_net import myNet_ocr_color

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASE_WEIGHTS = BASE_DIR / "models" / "plate_rec_color.pth"


def _log(jid: int, lines: list[str], msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    lines.append(line)
    del lines[:-200]
    try:
        store.update_job(jid, log="\n".join(lines))
    except Exception:
        pass


def decode_greedy(indices: list[int]) -> str:
    out = []
    prev = -1
    for idx in indices:
        if idx != prev and idx != 0 and idx < len(rules.PLATE_CHARS):
            out.append(rules.PLATE_CHARS[idx])
        prev = idx
    return "".join(out)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


class PlateDataset(Dataset):
    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        img = cv2.imread(item["image_path"])
        if img is None:
            raise FileNotFoundError(item["image_path"])
        img = cv2.resize(img, (rules.INPUT_W, rules.INPUT_H)).astype(np.float32)
        img = (img / 255.0 - rules.MEAN) / rules.STD
        tensor = torch.from_numpy(img.transpose(2, 0, 1))
        label = rules.encode(item["correct_text"])
        color = rules.COLORS.index(item["correct_color"]) if item.get("correct_color") in rules.COLORS else -1
        return tensor, label, color


def collate(batch):
    images = torch.stack([b[0] for b in batch])
    labels: list[int] = []
    lengths: list[int] = []
    colors: list[int] = []
    for _, label, color in batch:
        labels.extend(label)
        lengths.append(len(label))
        colors.append(color)
    return (
        images,
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(colors, dtype=torch.long),
    )


def evaluate(net, items: list[dict], device, batch_size: int = 32) -> dict:
    if not items:
        return {}
    loader = DataLoader(PlateDataset(items), batch_size=batch_size, shuffle=False, collate_fn=collate)
    net.eval()
    n = 0
    exact = 0
    char_sum = 0.0
    legal = 0
    color_total = 0
    color_ok = 0
    with torch.no_grad():
        for images, _, _, colors in loader:
            images = images.to(device)
            logits, color_logits = net(images)
            preds = logits.argmax(dim=2).cpu().tolist()
            color_pred = color_logits.argmax(dim=1).cpu().tolist() if color_logits is not None else []
            colors_list = colors.tolist()
            for i, pred_idx in enumerate(preds):
                ref = items[n]["correct_text"]
                hyp = decode_greedy(pred_idx)
                n += 1
                if hyp == ref:
                    exact += 1
                denom = max(1, len(ref))
                char_sum += max(0.0, 1.0 - levenshtein(ref, hyp) / denom)
                if rules.text_ok(hyp):
                    legal += 1
                if i < len(color_pred) and colors_list[i] >= 0:
                    color_total += 1
                    if color_pred[i] == colors_list[i]:
                        color_ok += 1
    return {
        "n": n,
        "exact_acc": round(exact / n, 4) if n else 0.0,
        "char_acc": round(char_sum / n, 4) if n else 0.0,
        "legal_rate": round(legal / n, 4) if n else 0.0,
        "color_acc": round(color_ok / color_total, 4) if color_total else 0.0,
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
    try:
        params = job.get("params") or {}
        epochs = max(1, int(params.get("epochs", 8)))
        lr = float(params.get("lr", 1e-4))
        batch_size = max(1, int(params.get("batch_size", 16)))
        val_ratio = max(0.0, min(float(params.get("val_ratio", 0.15)), 0.5))
        color_weight = float(params.get("color_weight", 0.2))
        seed = int(params.get("seed", 42))
        version_req = str(params.get("version") or "").strip()
        base_weights = str(params.get("base_weights") or "").strip()

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        # 训练设备：页面勾选的 auto（自动选卡）/ cpu / 单卡 "0" / 多卡 "0,1"（多卡用 DataParallel）
        device_param = str(params.get("device") or "auto").strip().lower()
        if device_param == "cpu" or not torch.cuda.is_available():
            device, gpu_ids = torch.device("cpu"), []
        else:
            if device_param in ("", "auto"):
                ids = [0]
            else:
                ids = [int(x) for x in device_param.split(",") if x.strip().isdigit()]
                ids = [i for i in ids if 0 <= i < torch.cuda.device_count()] or [0]
            device, gpu_ids = torch.device(f"cuda:{ids[0]}"), ids
        # 训练只用本任务所属国家的样本，避免不同国家的车牌字符集混在一起
        country = store.normalize_country(job.get("country"))
        _log(jid, lines, f"任务 #{jid} 开始：国家={country} epochs={epochs} lr={lr} batch={batch_size} device={device}")

        raw = store.labeled_samples(country=country)
        items: list[dict] = []
        skipped = 0
        for item in raw:
            text = item.get("correct_text") or ""
            if not rules.text_ok(text) or not Path(item["image_path"]).exists():
                skipped += 1
                continue
            try:
                rules.encode(text)
            except ValueError:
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
        _log(jid, lines, f"样本：总计 {len(items)}（跳过 {skipped}），训练 {len(train_items)}，验证 {len(val_items)}")

        base_path = Path(base_weights) if base_weights else DEFAULT_BASE_WEIGHTS
        if not base_path.is_absolute():
            base_path = BASE_DIR / base_path
        ckpt = torch.load(str(base_path), map_location="cpu")
        cfg = ckpt.get("cfg")
        state = ckpt.get("state_dict", ckpt)
        net = myNet_ocr_color(
            cfg=cfg, num_classes=len(rules.PLATE_CHARS), export=True, color_num=len(rules.COLORS)
        )
        missing, unexpected = net.load_state_dict(state, strict=False)
        _log(jid, lines, f"加载基础权重 {base_path.name}，缺失键 {len(missing)}，多余键 {len(unexpected)}")
        net.to(device)
        if len(gpu_ids) > 1:
            net = nn.DataParallel(net, device_ids=gpu_ids)

        optimizer = torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
        )
        ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
        color_loss = nn.CrossEntropyLoss(ignore_index=-1)
        loader = DataLoader(
            PlateDataset(train_items), batch_size=batch_size, shuffle=True, collate_fn=collate
        )

        for epoch in range(1, epochs + 1):
            net.train()
            total = 0.0
            ctc_sum = 0.0
            col_sum = 0.0
            seen = 0
            for images, labels, lengths, colors in loader:
                images = images.to(device)
                labels = labels.to(device)
                lengths = lengths.to(device)
                colors = colors.to(device)
                logits, color_logits = net(images)
                log_probs = F.log_softmax(logits, dim=2).permute(1, 0, 2)
                t_len = torch.full((images.size(0),), log_probs.size(0), dtype=torch.long, device=device)
                loss_ctc = ctc_loss(log_probs, labels, t_len, lengths)
                if color_logits is not None:
                    loss_col = color_loss(color_logits, colors)
                else:
                    loss_col = torch.zeros((), device=device)
                loss = loss_ctc + color_weight * loss_col
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()
                b = images.size(0)
                total += loss.item() * b
                ctc_sum += loss_ctc.item() * b
                col_sum += loss_col.item() * b
                seen += b
            seen = max(1, seen)
            msg = (f"epoch {epoch}/{epochs} loss={total / seen:.4f} "
                   f"(ctc={ctc_sum / seen:.4f} color={col_sum / seen:.4f})")
            if val_items:
                vm = evaluate(net, val_items, device, batch_size)
                msg += f" val_exact={vm['exact_acc']:.3f} val_legal={vm['legal_rate']:.3f}"
            _log(jid, lines, msg)

        train_metrics = evaluate(net, train_items, device, batch_size)
        val_metrics = evaluate(net, val_items, device, batch_size)
        all_metrics = evaluate(net, items, device, batch_size)

        # 与当前激活中的旧模型在同一验证集上对比，判断是否真的更优
        base_model = store.latest_model(kind="rec")
        base_version = base_model["version"] if base_model else ""
        base_metrics: dict = {}
        if base_model and val_items:
            try:
                old_path = Path(base_model["path"])
                if old_path.exists():
                    old_ckpt = torch.load(str(old_path), map_location="cpu")
                    old_net = myNet_ocr_color(
                        cfg=old_ckpt.get("cfg"), num_classes=len(rules.PLATE_CHARS),
                        export=True, color_num=len(rules.COLORS),
                    )
                    old_net.load_state_dict(old_ckpt.get("state_dict", old_ckpt), strict=False)
                    old_net.to(device)
                    base_metrics = evaluate(old_net, val_items, device, batch_size)
                    del old_net
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            except Exception as exc:
                _log(jid, lines, f"旧模型对比评估失败：{exc}")

        metrics = {
            "samples": len(items),
            "train": len(train_items),
            "val": len(val_items),
            "train_exact_acc": train_metrics.get("exact_acc", 0.0),
            "train_char_acc": train_metrics.get("char_acc", 0.0),
            "train_legal_rate": train_metrics.get("legal_rate", 0.0),
            "val_exact_acc": val_metrics.get("exact_acc", 0.0),
            "val_char_acc": val_metrics.get("char_acc", 0.0),
            "val_legal_rate": val_metrics.get("legal_rate", 0.0),
            "color_acc": all_metrics.get("color_acc", 0.0),
            "base_version": base_version,
        }
        base_exact = base_metrics.get("exact_acc")
        if base_exact is not None:
            metrics["base_val_exact_acc"] = base_exact
            metrics["base_val_char_acc"] = base_metrics.get("char_acc", 0.0)
            metrics["delta_val_exact_acc"] = round(val_metrics.get("exact_acc", 0.0) - base_exact, 4)
            metrics["delta_val_char_acc"] = round(
                val_metrics.get("char_acc", 0.0) - base_metrics.get("char_acc", 0.0), 4
            )
            _log(jid, lines,
                 f"新旧对比：val_exact_acc 新={val_metrics.get('exact_acc', 0.0):.4f} "
                 f"旧({base_version})={base_exact:.4f} "
                 f"delta={metrics['delta_val_exact_acc']:+.4f}")
        _log(jid, lines, "评测：" + str(metrics).replace("'", '"'))

        version = re.sub(r"[^A-Za-z0-9_.-]", "-", version_req) if version_req else ""
        if not version:
            version = "rec-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        store.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = store.MODELS_DIR / f"{version}.pth"
        if out_path.exists():
            version = f"{version}-{datetime.now().strftime('%H%M%S')}"
            out_path = store.MODELS_DIR / f"{version}.pth"
        base_net = net.module if isinstance(net, nn.DataParallel) else net
        torch.save({"cfg": cfg, "state_dict": base_net.state_dict()}, str(out_path))
        sha = _sha256(out_path)
        _log(jid, lines, f"模型已保存：{out_path} ({out_path.stat().st_size // 1024} KB) sha256={sha[:12]}")

        active = True
        exact_acc = val_metrics.get("exact_acc", 0.0)
        if val_items and exact_acc < 0.5:
            active = False
            _log(jid, lines, "验证集整牌准确率 < 0.5，模型已注册但不自动激活，请在页面上人工确认")
        elif base_exact is not None and exact_acc < base_exact:
            active = False
            _log(jid, lines,
                 f"验证集整牌准确率 {exact_acc:.4f} 低于旧模型 {base_version} 的 {base_exact:.4f}，"
                 "模型已注册但不自动激活，请在页面上人工确认")
        model = store.register_model(version, "rec", str(out_path), metrics, sha, active=active)
        _log(jid, lines, f"模型版本已注册：{version} active={active}")
        try:
            from . import label_release

            rel_jobs = label_release.auto_release(version, "rec", out_path, imgsz=rules.INPUT_H)
            if rel_jobs:
                _log(jid, lines, f"已自动提交产物转换任务：{', '.join(j['job_id'] for j in rel_jobs)}")
        except Exception as exc:
            _log(jid, lines, f"自动提交产物转换失败：{exc}")
        store.update_job(jid, status="done", finished_at=time.time(),
                         model_id=model["id"], log="\n".join(lines))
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


if __name__ == "__main__":
    sys.exit(main())
