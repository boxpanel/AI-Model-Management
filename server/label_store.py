# -*- coding: utf-8 -*-
"""云端 SQLite 存储层：样本、标注、训练任务、模型版本。

每次操作新建连接（WAL + busy_timeout），避免 FastAPI 多线程与训练子进程
共享连接产生冲突。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

DATA_DIR = Path(os.getenv("CLOUD_DATA_DIR", str(Path(__file__).resolve().parent.parent / "label_data")))
SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = DATA_DIR / "models"
LOGS_DIR = DATA_DIR / "logs"
DB_PATH = DATA_DIR / "cloud.db"

# 内置目标检测类别，名称与顺序必须与客户端 app/detector.py 的 CN_NAMES / 训练标签一致
DEFAULT_DET_CLASSES = [
    ("person", "行人"),
    ("bicycle", "自行车"),
    ("car", "小汽车"),
    ("motorcycle", "摩托车"),
    ("bus", "公交车"),
    ("truck", "卡车"),
    ("traffic light", "红绿灯"),
    ("stop sign", "停车标志"),
    ("road_sign", "路牌"),
]

# 车牌检测（YOLO-pose）固定两类，顺序必须与 yolo26s-plate-detect.pt 的标签一致：
# 0=单层 1=双层。改顺序会让训练标签错位，所以不允许增删
DEFAULT_PDET_CLASSES = [
    ("single", "单层"),
    ("double", "双层"),
]

# 有类别表的模型类型；rec 是字符分类，不走类别表
CLASS_KINDS = ("det", "pdet")

# 车牌规则所属国家。不同国家的字符集/格式规则不同，样本与训练任务按国家隔离，
# 避免 A 国样本混进 B 国训练；新增国家时在这里登记，并补充对应的字符规则
COUNTRIES = [("CN", "中国")]
DEFAULT_COUNTRY = "CN"


def normalize_country(value: str | None) -> str:
    """把客户端上报的国家统一成登记过的代码，未知或缺省一律按默认国家处理。"""
    code = (value or "").strip().upper()
    allowed = {c for c, _ in COUNTRIES}
    return code if code in allowed else DEFAULT_COUNTRY


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=15000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with _conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                image TEXT NOT NULL,
                pred_text TEXT DEFAULT '',
                pred_conf REAL DEFAULT 0,
                pred_color TEXT DEFAULT '',
                valid INTEGER DEFAULT 0,
                source TEXT DEFAULT 'auto',
                track_id INTEGER,
                extra TEXT DEFAULT '{}',
                correct_text TEXT DEFAULT '',
                correct_color TEXT DEFAULT '',
                status TEXT DEFAULT 'pending',
                device_id TEXT DEFAULT '',
                client_ip TEXT DEFAULT '',
                kind TEXT DEFAULT 'rec',
                boxes TEXT DEFAULT '',
                country TEXT DEFAULT 'CN'
            );
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT UNIQUE NOT NULL,
                kind TEXT DEFAULT 'rec',
                path TEXT NOT NULL,
                metrics TEXT DEFAULT '{}',
                sha256 TEXT DEFAULT '',
                created_at REAL NOT NULL,
                active INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS train_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                status TEXT DEFAULT 'queued',
                created_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                params TEXT DEFAULT '{}',
                log TEXT DEFAULT '',
                model_id INTEGER,
                error TEXT DEFAULT '',
                country TEXT DEFAULT 'CN'
            );
            CREATE TABLE IF NOT EXISTS det_classes (
                kind TEXT DEFAULT 'det',
                name TEXT,
                cn TEXT DEFAULT '',
                sort INTEGER DEFAULT 0,
                builtin INTEGER DEFAULT 0,
                PRIMARY KEY (kind, name)
            );
            CREATE TABLE IF NOT EXISTS device_models (
                device_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                model_name TEXT DEFAULT '',
                sha256 TEXT DEFAULT '',
                version TEXT DEFAULT '',
                updated_at REAL NOT NULL,
                PRIMARY KEY (device_id, kind)
            );
            """
        )
        # 旧库迁移：补充设备标识与来源 IP 列
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(samples)")}
        if "device_id" not in cols:
            conn.execute("ALTER TABLE samples ADD COLUMN device_id TEXT DEFAULT ''")
        if "client_ip" not in cols:
            conn.execute("ALTER TABLE samples ADD COLUMN client_ip TEXT DEFAULT ''")
        # 旧库迁移：区分车牌识别样本（rec）与目标检测样本（det），det 的标注框存 boxes
        if "kind" not in cols:
            conn.execute("ALTER TABLE samples ADD COLUMN kind TEXT DEFAULT 'rec'")
        if "boxes" not in cols:
            conn.execute("ALTER TABLE samples ADD COLUMN boxes TEXT DEFAULT ''")
        # 旧库迁移：样本按国家归档；历史数据都是中国车牌规则采集的
        if "country" not in cols:
            conn.execute("ALTER TABLE samples ADD COLUMN country TEXT DEFAULT 'CN'")
        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_samples_status_id ON samples(status, id DESC);
            CREATE INDEX IF NOT EXISTS idx_samples_device_id ON samples(device_id, id DESC);
            CREATE INDEX IF NOT EXISTS idx_samples_created_at ON samples(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_samples_kind_status ON samples(kind, status, id DESC);
            CREATE INDEX IF NOT EXISTS idx_samples_country_kind ON samples(country, kind, status, id DESC);
            """
        )
        job_cols = {row["name"] for row in conn.execute("PRAGMA table_info(train_jobs)")}
        if "country" not in job_cols:
            conn.execute("ALTER TABLE train_jobs ADD COLUMN country TEXT DEFAULT 'CN'")
        # 旧库迁移：类别表原先只有目标检测一套，补上 kind 列并按检测类别归档
        cls_cols = {row["name"] for row in conn.execute("PRAGMA table_info(det_classes)")}
        if "kind" not in cls_cols:
            conn.execute("ALTER TABLE det_classes RENAME TO det_classes_old")
            conn.executescript(
                """
                CREATE TABLE det_classes (
                    kind TEXT DEFAULT 'det',
                    name TEXT,
                    cn TEXT DEFAULT '',
                    sort INTEGER DEFAULT 0,
                    builtin INTEGER DEFAULT 0,
                    PRIMARY KEY (kind, name)
                );
                """
            )
            conn.execute(
                """INSERT OR IGNORE INTO det_classes (kind, name, cn, sort, builtin)
                   SELECT 'det', name, cn, sort, builtin FROM det_classes_old"""
            )
            conn.execute("DROP TABLE det_classes_old")
        # 初始化各类模型的内置类别（与训练标签顺序一致），已有记录不覆盖
        for kind, builtin in (("det", DEFAULT_DET_CLASSES), ("pdet", DEFAULT_PDET_CLASSES)):
            conn.executemany(
                "INSERT OR IGNORE INTO det_classes (kind, name, cn, sort, builtin) VALUES (?, ?, ?, ?, 1)",
                [(kind, n, cn, i) for i, (n, cn) in enumerate(builtin)],
            )


def list_det_classes(kind: str = "det") -> list[dict]:
    """按排序返回某类模型（det/pdet）的类别，含中文名与是否内置。"""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT name, cn, builtin FROM det_classes WHERE kind = ? ORDER BY sort, name",
            (kind,),
        ).fetchall()
    return [{"name": r["name"], "cn": r["cn"], "builtin": bool(r["builtin"])} for r in rows]


def upsert_det_class(name: str, cn: str, kind: str = "det") -> None:
    """新增类别或修改类别中文名；已存在的类别只更新中文，不改排序。"""
    with _conn() as conn:
        row = conn.execute(
            "SELECT sort FROM det_classes WHERE kind = ? AND name = ?", (kind, name)
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE det_classes SET cn = ? WHERE kind = ? AND name = ?", (cn, kind, name)
            )
        else:
            nxt = conn.execute(
                "SELECT COALESCE(MAX(sort), -1) + 1 FROM det_classes WHERE kind = ?", (kind,)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO det_classes (kind, name, cn, sort, builtin) VALUES (?, ?, ?, ?, 0)",
                (kind, name, cn, nxt),
            )


def delete_det_class(name: str, kind: str = "det") -> bool:
    """删除自定义类别；内置类别不允许删除。"""
    with _conn() as conn:
        row = conn.execute(
            "SELECT builtin FROM det_classes WHERE kind = ? AND name = ?", (kind, name)
        ).fetchone()
        if not row or row["builtin"]:
            return False
        conn.execute("DELETE FROM det_classes WHERE kind = ? AND name = ?", (kind, name))
    return True


def _row_sample(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    item = dict(row)
    item["valid"] = bool(item.get("valid"))
    try:
        item["extra"] = json.loads(item.get("extra") or "{}")
    except ValueError:
        item["extra"] = {}
    raw_boxes = item.get("boxes") or ""
    try:
        parsed = json.loads(raw_boxes) if raw_boxes else []
        item["boxes"] = parsed if isinstance(parsed, list) else []
    except ValueError:
        item["boxes"] = []
    item["image_url"] = f"/api/label/samples/{item['id']}/image"
    return item


def add_sample(data: bytes, pred_text: str = "", pred_conf: float = 0.0,
               pred_color: str = "", valid: bool = False, source: str = "auto",
               track_id: int | None = None, extra: dict | None = None,
               correct_text: str = "", correct_color: str = "",
               status: str = "pending", device_id: str = "",
               client_ip: str = "", kind: str = "rec",
               boxes: list | None = None, country: str = DEFAULT_COUNTRY) -> dict:
    name = f"{uuid.uuid4().hex}.jpg"
    (SAMPLES_DIR / name).write_bytes(data)
    boxes_text = json.dumps(boxes, ensure_ascii=False) if boxes is not None else ""
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO samples
               (created_at, image, pred_text, pred_conf, pred_color, valid, source,
                track_id, extra, correct_text, correct_color, status,
                device_id, client_ip, kind, boxes, country)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (time.time(), name, pred_text, float(pred_conf), pred_color,
             1 if valid else 0, source, track_id,
             json.dumps(extra or {}, ensure_ascii=False),
             correct_text, correct_color, status, device_id, client_ip,
             kind, boxes_text, normalize_country(country)),
        )
        sid = cur.lastrowid
    return get_sample(sid)  # type: ignore[return-value]


def get_sample(sid: int) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM samples WHERE id = ?", (sid,)).fetchone()
    return _row_sample(row)


def sample_image_path(sample: dict) -> Path:
    return SAMPLES_DIR / sample["image"]


def list_samples(status: str | None = None, limit: int = 200, offset: int = 0,
                 device_id: str | None = None, kind: str | None = None,
                 country: str | None = None) -> list[dict]:
    sql = "SELECT * FROM samples"
    args: list = []
    conds: list[str] = []
    if status:
        conds.append("status = ?")
        args.append(status)
    if device_id:
        conds.append("device_id = ?")
        args.append(device_id)
    if kind:
        conds.append("kind = ?")
        args.append(kind)
    if country:
        conds.append("country = ?")
        args.append(normalize_country(country))
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
    args += [int(limit), int(offset)]
    with _conn() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_row_sample(r) for r in rows]  # type: ignore[misc]


def list_devices(limit: int = 500, kind: str | None = None,
                 country: str | None = None) -> list[dict]:
    sql = """SELECT device_id, country,
                    (SELECT client_ip FROM samples s2
                     WHERE s2.device_id = samples.device_id AND s2.client_ip != ''
                     ORDER BY id DESC LIMIT 1) AS client_ip,
                    COUNT(*) AS n, MAX(created_at) AS last_seen
             FROM samples"""
    args: list = []
    conds: list[str] = []
    if kind:
        conds.append("kind = ?")
        args.append(kind)
    if country:
        conds.append("country = ?")
        args.append(normalize_country(country))
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    sql += " GROUP BY device_id, country ORDER BY n DESC LIMIT ?"
    args.append(int(limit))
    with _conn() as conn:
        rows = conn.execute(sql, args).fetchall()
        return _attach_device_models(conn, [
            {"device_id": r["device_id"] or "", "country": r["country"] or DEFAULT_COUNTRY,
             "client_ip": r["client_ip"] or "", "count": r["n"], "last_seen": r["last_seen"]}
            for r in rows
        ])


def _row_device_model(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    return {
        "device_id": row["device_id"],
        "kind": row["kind"],
        "model_name": row["model_name"] or "",
        "sha256": row["sha256"] or "",
        "version": row["version"] or "",
        "updated_at": row["updated_at"],
    }


def upsert_device_model(device_id: str, kind: str, model_name: str = "", sha256: str = "",
                        version: str = "", updated_at: float | None = None) -> dict:
    """记录设备当前加载的模型指纹；同一 device_id+kind 覆盖更新。"""
    ts = time.time() if updated_at is None else float(updated_at)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO device_models (device_id, kind, model_name, sha256, version, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(device_id, kind) DO UPDATE SET
                   model_name = excluded.model_name,
                   sha256 = excluded.sha256,
                   version = excluded.version,
                   updated_at = excluded.updated_at""",
            (device_id, kind, model_name, sha256, version, ts),
        )
        row = conn.execute(
            "SELECT * FROM device_models WHERE device_id = ? AND kind = ?", (device_id, kind)
        ).fetchone()
    return _row_device_model(row)  # type: ignore[return-value]


def list_device_models(device_id: str | None = None) -> list[dict]:
    """返回设备上报的模型记录（指定 device_id 时只返回该设备），按设备与类型排序。"""
    sql = "SELECT * FROM device_models"
    args: list = []
    if device_id:
        sql += " WHERE device_id = ?"
        args.append(device_id)
    sql += " ORDER BY device_id, kind"
    with _conn() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_row_device_model(r) for r in rows]  # type: ignore[misc]


def _attach_device_models(conn: sqlite3.Connection, devices: list[dict]) -> list[dict]:
    """给设备列表附加各自上报的模型指纹：{kind: {model_name, sha256, version, updated_at}}。"""
    rows = conn.execute("SELECT * FROM device_models ORDER BY device_id, kind").fetchall()
    mapping: dict[str, dict[str, dict]] = {}
    for row in rows:
        item = _row_device_model(row)
        mapping.setdefault(item["device_id"], {})[item["kind"]] = {
            k: item[k] for k in ("model_name", "sha256", "version", "updated_at")
        }
    for dev in devices:
        dev["models"] = mapping.get(dev["device_id"], {})
    return devices


def label_sample(sid: int, correct_text: str, correct_color: str, status: str,
                 boxes: str | None = None) -> dict | None:
    sets = ["correct_text = ?", "correct_color = ?", "status = ?"]
    args: list = [correct_text, correct_color, status]
    if boxes is not None:
        sets.append("boxes = ?")
        args.append(boxes)
    args.append(sid)
    with _conn() as conn:
        cur = conn.execute(f"UPDATE samples SET {', '.join(sets)} WHERE id = ?", args)
        if cur.rowcount == 0:
            return None
    return get_sample(sid)


def label_det_sample(sid: int, boxes: str, status: str = "labeled") -> dict | None:
    """保存目标检测样本的标注框（JSON 字符串），不改动车牌标注字段。"""
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE samples SET boxes = ?, status = ? WHERE id = ?",
            (boxes, status, sid),
        )
        if cur.rowcount == 0:
            return None
    return get_sample(sid)


def set_sample_status(sid: int, status: str) -> dict | None:
    """只改样本状态，保留已有标注内容。"""
    with _conn() as conn:
        cur = conn.execute("UPDATE samples SET status = ? WHERE id = ?", (status, sid))
        if cur.rowcount == 0:
            return None
    return get_sample(sid)


def delete_sample(sid: int) -> bool:
    sample = get_sample(sid)
    if not sample:
        return False
    with _conn() as conn:
        conn.execute("DELETE FROM samples WHERE id = ?", (sid,))
    try:
        sample_image_path(sample).unlink(missing_ok=True)
    except OSError:
        pass
    return True


def counts(kind: str | None = None, country: str | None = None) -> dict:
    out = {"total": 0, "pending": 0, "labeled": 0, "ignored": 0}
    sql = "SELECT status, COUNT(*) AS n FROM samples"
    args: list = []
    conds: list[str] = []
    if kind:
        conds.append("kind = ?")
        args.append(kind)
    if country:
        conds.append("country = ?")
        args.append(normalize_country(country))
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    sql += " GROUP BY status"
    with _conn() as conn:
        for row in conn.execute(sql, args):
            out[row["status"]] = row["n"]
            out["total"] += row["n"]
    return out


def labeled_samples(kind: str = "rec", country: str = DEFAULT_COUNTRY) -> list[dict]:
    """取某国家某类模型的已标注样本；训练只在该国家内部进行，避免字符集混用。"""
    if kind in ("det", "pdet"):
        cond = "status = 'labeled' AND boxes IS NOT NULL AND boxes != ''"
    else:
        cond = "status = 'labeled' AND correct_text != ''"
    with _conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM samples WHERE kind = ? AND country = ? AND {cond} ORDER BY id",
            (kind, normalize_country(country)),
        ).fetchall()
    items = []
    for row in rows:
        item = _row_sample(row)
        item["image_path"] = str(sample_image_path(item))
        items.append(item)
    return items


# ---------- 训练任务 ----------

def _row_job(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    item = dict(row)
    try:
        item["params"] = json.loads(item.get("params") or "{}")
    except ValueError:
        item["params"] = {}
    return item


def create_job(params: dict, country: str = DEFAULT_COUNTRY) -> int:
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO train_jobs (status, created_at, params, country) VALUES ('queued', ?, ?, ?)",
            (time.time(), json.dumps(params or {}, ensure_ascii=False), normalize_country(country)),
        )
        return int(cur.lastrowid)


_JOB_FIELDS = {"status", "started_at", "finished_at", "params", "log", "model_id", "error"}


def update_job(jid: int, **fields) -> None:
    sets = []
    args: list = []
    for key, value in fields.items():
        if key not in _JOB_FIELDS:
            continue
        if key == "params" and not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False)
        sets.append(f"{key} = ?")
        args.append(value)
    if not sets:
        return
    args.append(jid)
    with _conn() as conn:
        conn.execute(f"UPDATE train_jobs SET {', '.join(sets)} WHERE id = ?", args)


def get_job(jid: int) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM train_jobs WHERE id = ?", (jid,)).fetchone()
    return _row_job(row)


def list_jobs(limit: int = 20, country: str | None = None) -> list[dict]:
    sql = "SELECT * FROM train_jobs"
    args: list = []
    if country:
        sql += " WHERE country = ?"
        args.append(normalize_country(country))
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(int(limit))
    with _conn() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_row_job(r) for r in rows]  # type: ignore[misc]


def running_job() -> dict | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM train_jobs WHERE status IN ('queued', 'running') ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return _row_job(row)


# ---------- 模型版本 ----------

def _row_model(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    item = dict(row)
    item["active"] = bool(item.get("active"))
    try:
        item["metrics"] = json.loads(item.get("metrics") or "{}")
    except ValueError:
        item["metrics"] = {}
    item["download_url"] = f"/api/label/models/{item['version']}/download"
    return item


def register_model(version: str, kind: str, path: str, metrics: dict,
                   sha256: str, active: bool = True) -> dict:
    with _conn() as conn:
        if active:
            conn.execute("UPDATE models SET active = 0 WHERE kind = ?", (kind,))
        conn.execute(
            """INSERT INTO models (version, kind, path, metrics, sha256, created_at, active)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (version, kind, path, json.dumps(metrics or {}, ensure_ascii=False),
             sha256, time.time(), 1 if active else 0),
        )
    return get_model(version)  # type: ignore[return-value]


def get_model(version: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM models WHERE version = ?", (version,)).fetchone()
    return _row_model(row)


def list_models(kind: str | None = None) -> list[dict]:
    sql = "SELECT * FROM models"
    args: list = []
    if kind:
        sql += " WHERE kind = ?"
        args.append(kind)
    sql += " ORDER BY id DESC"
    with _conn() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_row_model(r) for r in rows]  # type: ignore[misc]


def latest_model(kind: str = "rec") -> dict | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM models WHERE kind = ? AND active = 1 ORDER BY id DESC LIMIT 1",
            (kind,),
        ).fetchone()
    return _row_model(row)


def activate_model(version: str) -> dict | None:
    model = get_model(version)
    if not model:
        return None
    with _conn() as conn:
        conn.execute("UPDATE models SET active = 0 WHERE kind = ?", (model["kind"],))
        conn.execute("UPDATE models SET active = 1 WHERE version = ?", (version,))
    return get_model(version)


def device_model_mismatch() -> list[dict]:
    """列出设备上报的模型 sha256 与云端同类型激活模型不一致的项。

    云端该类型没有激活模型，或任一 sha256 为空时跳过该项。
    """
    active: dict[str, dict] = {}
    for kind in ("det", "pdet", "rec"):
        model = latest_model(kind)
        if model and model.get("sha256"):
            active[kind] = model
    out: list[dict] = []
    for item in list_device_models():
        cloud = active.get(item["kind"])
        if not cloud or not item["sha256"]:
            continue
        if item["sha256"] == cloud["sha256"]:
            continue
        out.append({
            "device_id": item["device_id"],
            "kind": item["kind"],
            "device_sha": item["sha256"],
            "device_model": item["model_name"],
            "cloud_sha": cloud["sha256"],
            "cloud_version": cloud["version"],
        })
    return out


# ---------- 权重指纹 seed ----------

WEIGHT_EXTS = (".pt", ".pth")


def infer_weight_kind(path: Path) -> str:
    """由权重文件名推断模型类型：plate-detect → pdet，rec → rec，其余 → det。"""
    lowered = path.name.lower()
    if "plate-detect" in lowered or "plate_detect" in lowered:
        return "pdet"
    if "rec" in lowered:
        return "rec"
    return "det"


def _model_sha256(path: Path) -> str:
    """流式计算整文件 sha256，返回小写 hex。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_models_from_dir() -> dict[str, int]:
    """扫描 MODELS_DIR 下的权重文件，把尚未登记的权重（按 kind+sha256）注册为模型。

    仅当该类型还没有 active 记录时才注册并激活，不抢占已有 active 模型；
    目录为空时什么都不做。返回 {"registered": n, "skipped": m}。
    """
    out = {"registered": 0, "skipped": 0}
    if not MODELS_DIR.exists():
        return out
    for path in sorted(MODELS_DIR.iterdir()):
        if not path.is_file() or path.suffix.lower() not in WEIGHT_EXTS:
            continue
        try:
            if path.stat().st_size <= 0:
                continue
            sha = _model_sha256(path)
        except OSError as exc:
            log.warning("seed 模型跳过 %s: %s", path, exc)
            continue
        kind = infer_weight_kind(path)
        with _conn() as conn:
            has_active = conn.execute(
                "SELECT 1 FROM models WHERE kind = ? AND active = 1 LIMIT 1", (kind,)
            ).fetchone() is not None
            known = conn.execute(
                "SELECT 1 FROM models WHERE kind = ? AND sha256 = ? LIMIT 1", (kind, sha)
            ).fetchone() is not None
        if has_active or known:
            out["skipped"] += 1
            continue
        version = f"seed-{kind}-{sha[:12]}"
        base = version
        idx = 2
        while get_model(version) is not None:
            version = f"{base}-{idx}"
            idx += 1
        register_model(version, kind, str(path), {}, sha, active=True)
        log.info("已从权重文件登记模型：%s（%s，sha256=%s）", version, path.name, sha[:12])
        out["registered"] += 1
    return out


init_db()
