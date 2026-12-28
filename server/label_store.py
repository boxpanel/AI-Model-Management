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

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("CLOUD_DATA_DIR", str(BASE_DIR / "label_data")))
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

# 车牌检测（YOLO-pose）固定两类，顺序必须与 yolo26n-plate-detect.pt 的标签一致：
# 0=单层 1=双层。改顺序会让训练标签错位，所以不允许增删
DEFAULT_PDET_CLASSES = [
    ("single", "单层"),
    ("double", "双层"),
]

# 有类别表的模型类型；rec 是字符分类，不走类别表
CLASS_KINDS = ("det", "pdet")

# 模型产物层：按平台/格式/量化区分，挂在 models.version（训练源版本）下
ARTIFACT_FORMATS = ("pt", "pth", "onnx", "rknn")
# 同代兼容的平台（双向）；精确匹配优先，其次同代，最后 generic/any
PLATFORM_COMPAT = {
    "rk3568": ("rk3566",),
    "rk3566": ("rk3568",),
    "rk3588": ("rk3588s",),
    "rk3588s": ("rk3588",),
}
GENERIC_PLATFORMS = ("", "generic", "any")
PT_FORMATS = ("pt", "pth", "torch")
# 同优先级量化偏好顺序：fp16 > int8 > 空
# RKNN 的 INT8 对 YOLO 输出层（bbox + 置信度混在同一张量）容易量化失真，默认优先下发 fp16
QUANT_ORDER = {"fp16": 0, "int8": 1, "": 2}
# RKNN 允许的目标平台（与 rknn-toolkit2 保持一致）
RKNN_PLATFORMS = (
    "rk3562", "rk3566", "rk3568", "rk3576", "rk3588", "rk3588s",
    "rk3399pro", "rk1808", "rv1103", "rv1106", "rv1103b", "rv1106b",
)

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
                country TEXT DEFAULT 'CN',
                labeled_by TEXT DEFAULT '',
                labeled_at REAL
            );
            CREATE TABLE IF NOT EXISTS label_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_id INTEGER NOT NULL,
                kind TEXT DEFAULT 'rec',
                action TEXT DEFAULT 'label',
                username TEXT DEFAULT '',
                detail TEXT DEFAULT '',
                device_id TEXT DEFAULT '',
                country TEXT DEFAULT 'CN',
                created_at REAL NOT NULL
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
            CREATE TABLE IF NOT EXISTS model_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_version TEXT NOT NULL,
                kind TEXT NOT NULL,
                format TEXT NOT NULL,
                platform TEXT NOT NULL,
                quant TEXT DEFAULT '',
                path TEXT NOT NULL,
                meta_path TEXT DEFAULT '',
                sha256 TEXT NOT NULL,
                size INTEGER DEFAULT 0,
                created_at REAL,
                UNIQUE(source_version, format, platform, quant)
            );
            CREATE TABLE IF NOT EXISTS devices (
                device_id TEXT PRIMARY KEY,
                platform TEXT DEFAULT '',
                backend TEXT DEFAULT '',
                accelerator TEXT DEFAULT '',
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT DEFAULT '',
                kind TEXT DEFAULT '',
                platform TEXT DEFAULT '',
                format TEXT DEFAULT '',
                backend TEXT DEFAULT '',
                accelerator TEXT DEFAULT '',
                client_ip TEXT DEFAULT '',
                reason TEXT DEFAULT '',
                count INTEGER DEFAULT 1,
                created_at REAL NOT NULL,
                last_seen REAL NOT NULL,
                resolved INTEGER DEFAULT 0,
                UNIQUE(device_id, kind, platform, format)
            );
            """
        )
        # 旧库迁移：设备模型补充平台/后端/加速器/格式，区分 RKNN 与桌面 GPU 等不同形态
        dm_cols = {row["name"] for row in conn.execute("PRAGMA table_info(device_models)")}
        for col, ddl in (
            ("platform", "TEXT DEFAULT ''"),
            ("backend", "TEXT DEFAULT ''"),
            ("accelerator", "TEXT DEFAULT ''"),
            ("format", "TEXT DEFAULT ''"),
        ):
            if col not in dm_cols:
                conn.execute(f"ALTER TABLE device_models ADD COLUMN {col} {ddl}")
        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_artifacts_source ON model_artifacts(source_version, kind, format);
            CREATE INDEX IF NOT EXISTS idx_artifacts_kind ON model_artifacts(kind, format, platform);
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
        # 旧库迁移：记录标注人与标注时间
        if "labeled_by" not in cols:
            conn.execute("ALTER TABLE samples ADD COLUMN labeled_by TEXT DEFAULT ''")
        if "labeled_at" not in cols:
            conn.execute("ALTER TABLE samples ADD COLUMN labeled_at REAL")
        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_samples_status_id ON samples(status, id DESC);
            CREATE INDEX IF NOT EXISTS idx_samples_device_id ON samples(device_id, id DESC);
            CREATE INDEX IF NOT EXISTS idx_samples_created_at ON samples(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_samples_kind_status ON samples(kind, status, id DESC);
            CREATE INDEX IF NOT EXISTS idx_samples_country_kind ON samples(country, kind, status, id DESC);
            CREATE INDEX IF NOT EXISTS idx_label_records_time ON label_records(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_label_records_user ON label_records(username, created_at DESC);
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
                 country: str | None = None, labeled_by: str | None = None,
                 ts_from: float | None = None, ts_to: float | None = None) -> list[dict]:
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
    if labeled_by:
        conds.append("labeled_by = ?")
        args.append(labeled_by)
    if ts_from is not None:
        conds.append("COALESCE(labeled_at, created_at) >= ?")
        args.append(float(ts_from))
    if ts_to is not None:
        conds.append("COALESCE(labeled_at, created_at) <= ?")
        args.append(float(ts_to))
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
    keys = row.keys()
    return {
        "device_id": row["device_id"],
        "kind": row["kind"],
        "model_name": row["model_name"] or "",
        "sha256": row["sha256"] or "",
        "version": row["version"] or "",
        "platform": (row["platform"] if "platform" in keys else "") or "",
        "backend": (row["backend"] if "backend" in keys else "") or "",
        "accelerator": (row["accelerator"] if "accelerator" in keys else "") or "",
        "format": (row["format"] if "format" in keys else "") or "",
        "updated_at": row["updated_at"],
    }


def upsert_device_model(device_id: str, kind: str, model_name: str = "", sha256: str = "",
                        version: str = "", platform: str = "", backend: str = "",
                        accelerator: str = "", format: str = "",
                        updated_at: float | None = None) -> dict:
    """记录设备当前加载的模型指纹；同一 device_id+kind 覆盖更新。"""
    ts = time.time() if updated_at is None else float(updated_at)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO device_models
                   (device_id, kind, model_name, sha256, version, platform, backend, accelerator, format, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(device_id, kind) DO UPDATE SET
                   model_name = excluded.model_name,
                   sha256 = excluded.sha256,
                   version = excluded.version,
                   platform = excluded.platform,
                   backend = excluded.backend,
                   accelerator = excluded.accelerator,
                   format = excluded.format,
                   updated_at = excluded.updated_at""",
            (device_id, kind, model_name, sha256, version, platform, backend, accelerator, format, ts),
        )
        row = conn.execute(
            "SELECT * FROM device_models WHERE device_id = ? AND kind = ?", (device_id, kind)
        ).fetchone()
    return _row_device_model(row)  # type: ignore[return-value]


def upsert_device(device_id: str, platform: str = "", backend: str = "",
                  accelerator: str = "", updated_at: float | None = None) -> dict:
    """记录设备自身的平台/后端/加速器信息（设备级，与模型无关）。"""
    ts = time.time() if updated_at is None else float(updated_at)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO devices (device_id, platform, backend, accelerator, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(device_id) DO UPDATE SET
                   platform = CASE WHEN excluded.platform != '' THEN excluded.platform ELSE devices.platform END,
                   backend = CASE WHEN excluded.backend != '' THEN excluded.backend ELSE devices.backend END,
                   accelerator = CASE WHEN excluded.accelerator != '' THEN excluded.accelerator ELSE devices.accelerator END,
                   updated_at = excluded.updated_at""",
            (device_id, platform, backend, accelerator, ts),
        )
        row = conn.execute("SELECT * FROM devices WHERE device_id = ?", (device_id,)).fetchone()
    return dict(row)  # type: ignore[arg-type]


def get_device(device_id: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM devices WHERE device_id = ?", (device_id,)).fetchone()
    return dict(row) if row else None


def list_devices_info() -> dict[str, dict]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM devices").fetchall()
    return {r["device_id"]: dict(r) for r in rows}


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
        devs = list_devices_info()
    out = []
    for r in rows:
        item = _row_device_model(r)
        info = devs.get(item["device_id"]) or {}
        item["device_platform"] = info.get("platform") or ""
        item["device_backend"] = info.get("backend") or ""
        item["device_accelerator"] = info.get("accelerator") or ""
        out.append(item)
    return out


def _attach_device_models(conn: sqlite3.Connection, devices: list[dict]) -> list[dict]:
    """给设备列表附加各自上报的模型指纹与设备平台信息。"""
    rows = conn.execute("SELECT * FROM device_models ORDER BY device_id, kind").fetchall()
    mapping: dict[str, dict[str, dict]] = {}
    for row in rows:
        item = _row_device_model(row)
        mapping.setdefault(item["device_id"], {})[item["kind"]] = {
            k: item[k] for k in ("model_name", "sha256", "version", "platform", "backend",
                                 "accelerator", "format", "updated_at")
        }
    dev_rows = conn.execute("SELECT * FROM devices").fetchall()
    dev_info = {r["device_id"]: dict(r) for r in dev_rows}
    for dev in devices:
        dev["models"] = mapping.get(dev["device_id"], {})
        info = dev_info.get(dev["device_id"]) or {}
        dev["platform"] = info.get("platform") or ""
        dev["backend"] = info.get("backend") or ""
        dev["accelerator"] = info.get("accelerator") or ""
    return devices


_ACTION_OF_STATUS = {"labeled": "label", "ignored": "ignore", "pending": "pending"}


def _record_label_action(conn: sqlite3.Connection, sid: int, row: sqlite3.Row | None,
                         status: str, username: str, detail: str, now: float) -> None:
    """写入标注操作记录（谁在什么时间对哪个样本做了什么），供标注记录查询/审计。"""
    action = _ACTION_OF_STATUS.get(status, status)
    conn.execute(
        """INSERT INTO label_records
           (sample_id, kind, action, username, detail, device_id, country, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            sid,
            (row["kind"] if row else "rec") or "rec",
            action,
            (username or "").strip()[:64],
            (detail or "").strip()[:300],
            (row["device_id"] if row else "") or "",
            normalize_country(row["country"] if row else None),
            now,
        ),
    )


def label_sample(sid: int, correct_text: str, correct_color: str, status: str,
                 boxes: str | None = None, username: str = "",
                 detail: str | None = None) -> dict | None:
    now = time.time()
    sets = ["correct_text = ?", "correct_color = ?", "status = ?"]
    args: list = [correct_text, correct_color, status]
    if boxes is not None:
        sets.append("boxes = ?")
        args.append(boxes)
    if status == "pending":
        # 退回待标注：清空标注人/标注时间
        sets += ["labeled_by = ''", "labeled_at = NULL"]
    else:
        sets += ["labeled_by = ?", "labeled_at = ?"]
        args += [(username or "").strip(), now]
    args.append(sid)
    with _conn() as conn:
        row = conn.execute("SELECT kind, device_id, country FROM samples WHERE id = ?", (sid,)).fetchone()
        cur = conn.execute(f"UPDATE samples SET {', '.join(sets)} WHERE id = ?", args)
        if cur.rowcount == 0:
            return None
        if detail is None:
            detail = f"{correct_text} {correct_color}".strip() or ("忽略" if status == "ignored" else "")
        _record_label_action(conn, sid, row, status, username, detail, now)
    return get_sample(sid)


def label_det_sample(sid: int, boxes: str, status: str = "labeled", username: str = "",
                     detail: str | None = None) -> dict | None:
    """保存目标检测样本的标注框（JSON 字符串），不改动车牌标注字段。"""
    now = time.time()
    sets = ["boxes = ?", "status = ?"]
    args: list = [boxes, status]
    if status == "pending":
        sets += ["labeled_by = ''", "labeled_at = NULL"]
    else:
        sets += ["labeled_by = ?", "labeled_at = ?"]
        args += [(username or "").strip(), now]
    args.append(sid)
    with _conn() as conn:
        row = conn.execute("SELECT kind, device_id, country FROM samples WHERE id = ?", (sid,)).fetchone()
        cur = conn.execute(f"UPDATE samples SET {', '.join(sets)} WHERE id = ?", args)
        if cur.rowcount == 0:
            return None
        if detail is None:
            try:
                detail = f"{len(json.loads(boxes))} 个框"
            except Exception:
                detail = ""
        _record_label_action(conn, sid, row, status, username, detail, now)
    return get_sample(sid)


def set_sample_status(sid: int, status: str, username: str = "",
                      detail: str = "") -> dict | None:
    """只改样本状态，保留已有标注内容。"""
    now = time.time()
    with _conn() as conn:
        row = conn.execute("SELECT kind, device_id, country FROM samples WHERE id = ?", (sid,)).fetchone()
        if not row:
            return None
        if status == "pending":
            cur = conn.execute(
                "UPDATE samples SET status = ?, labeled_by = '', labeled_at = NULL WHERE id = ?",
                (status, sid),
            )
        else:
            cur = conn.execute(
                "UPDATE samples SET status = ?, labeled_by = ?, labeled_at = ? WHERE id = ?",
                (status, (username or "").strip(), now, sid),
            )
        if cur.rowcount == 0:
            return None
        default_detail = "忽略" if status == "ignored" else ("退回待标注" if status == "pending" else "")
        _record_label_action(conn, sid, row, status, username, detail or default_detail, now)
    return get_sample(sid)


def list_label_records(username: str | None = None, kind: str | None = None,
                       action: str | None = None, ts_from: float | None = None,
                       ts_to: float | None = None, limit: int = 100,
                       offset: int = 0) -> tuple[list[dict], int]:
    """查询标注操作记录（按时间倒序），支持按标注人/类型/操作/时间范围过滤。"""
    conds: list[str] = []
    args: list = []
    if username:
        conds.append("r.username = ?")
        args.append(username)
    if kind:
        conds.append("r.kind = ?")
        args.append(kind)
    if action:
        conds.append("r.action = ?")
        args.append(action)
    if ts_from is not None:
        conds.append("r.created_at >= ?")
        args.append(float(ts_from))
    if ts_to is not None:
        conds.append("r.created_at <= ?")
        args.append(float(ts_to))
    where = (" WHERE " + " AND ".join(conds)) if conds else ""
    with _conn() as conn:
        total_row = conn.execute(f"SELECT COUNT(*) AS n FROM label_records r{where}", args).fetchone()
        total = int(total_row["n"]) if total_row else 0
        rows = conn.execute(
            f"""SELECT r.id, r.sample_id, r.kind, r.action, r.username, r.detail,
                       r.device_id, r.country, r.created_at,
                       s.status AS sample_status, s.pred_text AS pred_text, s.pred_conf AS pred_conf
                FROM label_records r LEFT JOIN samples s ON s.id = r.sample_id
                {where}
                ORDER BY r.created_at DESC, r.id DESC LIMIT ? OFFSET ?""",
            args + [int(limit), int(offset)],
        ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["sample_status"] = item.get("sample_status") or ""
        items.append(item)
    return items, total


def list_labelers() -> list[str]:
    """历史标注记录中出现过的标注人（按最近操作倒序去重）。"""
    names: list[str] = []
    seen: set[str] = set()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT username FROM label_records WHERE username != '' ORDER BY created_at DESC LIMIT 500"
        ).fetchall()
    for row in rows:
        name = str(row["username"] or "").strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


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


def _delete_sample_rows(rows: list[sqlite3.Row]) -> int:
    """删除数据库记录与对应图片文件（rows 只含 id/image）。"""
    ids = [int(r["id"]) for r in rows]
    images = [str(r["image"] or "") for r in rows]
    if not ids:
        return 0
    with _conn() as conn:
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            conn.execute(f"DELETE FROM samples WHERE id IN ({marks})", chunk)
    for name in images:
        if not name:
            continue
        try:
            (SAMPLES_DIR / name).unlink(missing_ok=True)
        except OSError:
            pass
    return len(ids)


def delete_samples(ids: list[int] | None = None, status: str | None = None,
                   kind: str | None = None, device_id: str | None = None,
                   country: str | None = None) -> int:
    """批量删除样本，返回实际删除条数。

    优先按 ids 列表删除；否则按 status / kind / device_id / country 条件删除
    （至少需要一个条件，避免误删全表）。图片文件会一并删除。
    """
    if ids:
        clean: list[int] = []
        seen: set[int] = set()
        for raw in ids:
            try:
                v = int(raw)
            except (TypeError, ValueError):
                continue
            if v > 0 and v not in seen:
                seen.add(v)
                clean.append(v)
        if not clean:
            return 0
        rows: list[sqlite3.Row] = []
        with _conn() as conn:
            for i in range(0, len(clean), 500):
                chunk = clean[i:i + 500]
                marks = ",".join("?" * len(chunk))
                rows.extend(conn.execute(
                    f"SELECT id, image FROM samples WHERE id IN ({marks})", chunk
                ).fetchall())
        return _delete_sample_rows(rows)
    conds: list[str] = []
    args: list = []
    if status:
        conds.append("status = ?")
        args.append(status)
    if kind:
        conds.append("kind = ?")
        args.append(kind)
    if device_id:
        conds.append("device_id = ?")
        args.append(device_id)
    if country:
        conds.append("country = ?")
        args.append(normalize_country(country))
    if not conds:
        return 0
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, image FROM samples WHERE " + " AND ".join(conds), args
        ).fetchall()
    return _delete_sample_rows(rows)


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

def _model_platforms(model: dict) -> set[str]:
    """模型声明的适用平台集合（metrics.platforms）；空集表示通用模型。

    声明了 "" / "*" / "all" / "generic" 也视为通用模型：适用于所有未单独路由的平台。
    """
    raw = (model.get("metrics") or {}).get("platforms")
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    if not isinstance(raw, (list, tuple, set)):
        return set()
    out: set[str] = set()
    for item in raw:
        for p in str(item or "").replace(",", " ").split():
            p = p.strip().lower()
            if p in ("", "*", "all", "any", "generic"):
                return set()
            out.add(p)
    return out


def platform_family(platform: str) -> set[str]:
    """平台及其同代兼容平台的集合（rk3568 ↔ rk3566、rk3588 ↔ rk3588s）。"""
    p = (platform or "").strip().lower()
    if p in GENERIC_PLATFORMS:
        return set()
    fam = {p} | set(PLATFORM_COMPAT.get(p, ()))
    for key, compat in PLATFORM_COMPAT.items():
        if p in compat:
            fam.add(key)
    return fam


def _row_model(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    item = dict(row)
    item["active"] = bool(item.get("active"))
    try:
        item["metrics"] = json.loads(item.get("metrics") or "{}")
    except ValueError:
        item["metrics"] = {}
    item["platforms"] = sorted(_model_platforms(item))
    item["download_url"] = f"/api/label/models/{item['version']}/download"
    return item


def register_model(version: str, kind: str, path: str, metrics: dict,
                   sha256: str, active: bool = True) -> dict:
    with _conn() as conn:
        conn.execute(
            """INSERT INTO models (version, kind, path, metrics, sha256, created_at, active)
               VALUES (?, ?, ?, ?, ?, ?, 0)""",
            (version, kind, path, json.dumps(metrics or {}, ensure_ascii=False),
             sha256, time.time()),
        )
    if active:
        activate_model(version)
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


def latest_model(kind: str = "rec", platform: str = "") -> dict | None:
    """取该类型当前激活的源模型；platform 非空时按平台路由。

    路由规则：平台专用激活模型（metrics.platforms 命中该平台或同代兼容平台）优先，
    其次通用激活模型（未声明 platforms）；都没有时返回 None。
    不传 platform 时保持旧行为：优先通用激活模型，否则取最新 active。
    """
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM models WHERE kind = ? AND active = 1 ORDER BY id DESC",
            (kind,),
        ).fetchall()
    models = [_row_model(r) for r in rows]
    if not models:
        return None
    generic = next((m for m in models if not _model_platforms(m)), None)
    if not platform:
        return generic or models[0]
    fam = platform_family(platform)
    for m in models:
        plats = _model_platforms(m)
        if plats and (plats & fam):
            return m
    return generic


def activate_model(version: str) -> dict | None:
    """激活模型（按平台槽位）。

    - 通用模型（未声明 platforms）：沿用旧语义，独占该 kind 的激活位；
    - 平台专用模型（metrics.platforms 非空）：只顶掉同一平台族上已有的专用激活模型，
      通用模型保留为其它平台的兜底。
    """
    model = get_model(version)
    if not model:
        return None
    kind = model["kind"]
    plats = _model_platforms(model)
    fam: set[str] = set()
    for p in plats:
        fam |= platform_family(p)
    with _conn() as conn:
        if not plats:
            conn.execute("UPDATE models SET active = 0 WHERE kind = ?", (kind,))
        else:
            rows = conn.execute(
                "SELECT version, metrics FROM models WHERE kind = ? AND active = 1", (kind,)
            ).fetchall()
            for row in rows:
                try:
                    other_metrics = json.loads(row["metrics"] or "{}")
                except ValueError:
                    other_metrics = {}
                other = _model_platforms({"metrics": other_metrics})
                if other and (other & fam):
                    conn.execute("UPDATE models SET active = 0 WHERE version = ?", (row["version"],))
        conn.execute("UPDATE models SET active = 1 WHERE version = ?", (version,))
    return get_model(version)


def update_model_metrics(version: str, metrics: dict) -> dict | None:
    """合并更新模型的 metrics（如 imgsz / platforms 平台路由声明）。"""
    model = get_model(version)
    if not model:
        return None
    merged = dict(model.get("metrics") or {})
    merged.update(metrics or {})
    with _conn() as conn:
        conn.execute(
            "UPDATE models SET metrics = ? WHERE version = ?",
            (json.dumps(merged, ensure_ascii=False), version),
        )
    return get_model(version)


# ---------- 模型产物 ----------

def _norm_platform(platform: str | None) -> str:
    """平台名规范化：小写；空/any/generic 统一为空串表示通用。"""
    p = (platform or "").strip().lower()
    return "" if p in GENERIC_PLATFORMS else p


def _row_artifact(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    item = dict(row)
    item["quant"] = item.get("quant") or ""
    item["platform"] = item.get("platform") or ""
    item["meta_path"] = item.get("meta_path") or ""
    item["size"] = int(item.get("size") or 0)
    item["download_url"] = f"/api/label/models/artifact/{item['id']}/download"
    item["meta_url"] = f"/api/label/models/artifact/{item['id']}/meta"
    return item


def register_artifact(source_version: str, kind: str, format: str, platform: str,
                      quant: str, path: str, meta_path: str = "",
                      sha256: str = "", size: int = 0,
                      created_at: float | None = None) -> dict:
    """登记（或更新）一个模型产物；唯一键 (source_version, format, platform, quant)。"""
    fmt = (format or "").strip().lower()
    plat = (platform or "generic").strip().lower()
    if plat in ("", "any"):
        plat = "generic"
    q = (quant or "").strip().lower()
    p = Path(path)
    if not sha256 and p.is_file():
        sha256 = _model_sha256(p)
    if not size and p.is_file():
        size = p.stat().st_size
    ts = time.time() if created_at is None else float(created_at)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO model_artifacts
                   (source_version, kind, format, platform, quant, path, meta_path, sha256, size, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(source_version, format, platform, quant) DO UPDATE SET
                   kind = excluded.kind,
                   path = excluded.path,
                   meta_path = excluded.meta_path,
                   sha256 = excluded.sha256,
                   size = excluded.size,
                   created_at = excluded.created_at""",
            (source_version, kind, fmt, plat, q, str(path), meta_path or "",
             sha256, int(size or 0), ts),
        )
        row = conn.execute(
            """SELECT * FROM model_artifacts
               WHERE source_version = ? AND format = ? AND platform = ? AND quant = ?""",
            (source_version, fmt, plat, q),
        ).fetchone()
    # 该产物发布后，自动把匹配的缺失请求标记为已解决
    try:
        resolve_model_requests(kind=kind, format=fmt, platform=plat, quant=q)
    except Exception:
        pass
    return _row_artifact(row)  # type: ignore[return-value]


def get_artifact(artifact_id: int) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM model_artifacts WHERE id = ?", (artifact_id,)).fetchone()
    return _row_artifact(row)


def delete_artifact(artifact_id: int) -> bool:
    with _conn() as conn:
        cur = conn.execute("DELETE FROM model_artifacts WHERE id = ?", (int(artifact_id),))
        return cur.rowcount > 0


def list_artifacts(kind: str | None = None, source_version: str | None = None,
                   format: str | None = None) -> list[dict]:
    sql = "SELECT * FROM model_artifacts"
    args: list = []
    conds: list[str] = []
    if kind:
        conds.append("kind = ?")
        args.append(kind)
    if source_version:
        conds.append("source_version = ?")
        args.append(source_version)
    if format:
        conds.append("format = ?")
        args.append(format.strip().lower())
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    sql += " ORDER BY id DESC"
    with _conn() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_row_artifact(r) for r in rows]  # type: ignore[misc]


_ARTIFACT_SHA_CACHE: dict[tuple[str, int, int, int, str], bool] = {}


def artifact_file_valid(art: dict) -> bool:
    """校验产物文件存在且大小/sha256 与记录一致（sha 结果按文件 mtime 缓存）。

    文件被覆盖或丢失时返回 False，find_artifact 会忽略该记录，latest 返回 null 并触发
    按需自动转换，转换完成后 register_artifact 会覆盖更新这条失效记录（自愈）。
    """
    raw = str(art.get("path") or "").strip()
    if not raw:
        return False
    p = Path(raw)
    if not p.is_absolute():
        p = BASE_DIR / p
    try:
        st = p.stat()
    except OSError:
        return False
    if not p.is_file():
        return False
    size = int(art.get("size") or 0)
    if size and st.st_size != size:
        return False
    sha = (art.get("sha256") or "").strip().lower()
    if not sha:
        return True
    key = (str(p), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size), sha)
    cached = _ARTIFACT_SHA_CACHE.get(key)
    if cached is None:
        try:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            cached = h.hexdigest() == sha
        except OSError:
            cached = False
        if len(_ARTIFACT_SHA_CACHE) >= 256:
            _ARTIFACT_SHA_CACHE.clear()
        _ARTIFACT_SHA_CACHE[key] = cached
    return bool(cached)


def find_artifact(source_version: str, kind: str, format: str, platform: str = "",
                  quant: str | None = None) -> dict | None:
    """按平台优先级（精确 > 同代兼容 > 通用）与量化偏好（fp16 > int8 > 空）选择产物。

    - 文件不存在/大小或 sha256 与记录不一致的产物视为不可用，不参与选择（触发自愈转换）；
    - quant 仅对 RKNN 生效：明确请求 fp16 而云端只有 int8 时返回 None（避免下发输出层量化
      可能失效的 int8，交由 latest 触发按需转换）；请求 int8 无货时可回退到 fp16。
    """
    fmt = (format or "").strip().lower()
    plat = _norm_platform(platform)
    if not source_version or not kind or not fmt:
        return None
    with _conn() as conn:
        rows = conn.execute(
            """SELECT * FROM model_artifacts
               WHERE source_version = ? AND kind = ? AND format = ?""",
            (source_version, kind, fmt),
        ).fetchall()
    items = [_row_artifact(r) for r in rows]
    items = [a for a in items if artifact_file_valid(a)]
    if fmt == "rknn" and quant is not None and str(quant).strip():
        q_want = str(quant).strip().lower()
        exact = [a for a in items if (a.get("quant") or "").strip().lower() == q_want]
        if exact:
            items = exact
        elif q_want == "fp16":
            # 客户端明确要 fp16：不要降级成 int8
            return None
        # 其他量化请求（如 int8）不存在时允许回退到其他可用量化（通常是 fp16）
    if not items:
        return None
    compat = set(PLATFORM_COMPAT.get(plat, ())) if plat else set()

    def _rank(a: dict) -> tuple:
        ap = _norm_platform(a.get("platform"))
        if plat and ap == plat:
            tier = 0
        elif plat and ap in compat:
            tier = 1
        elif not ap:
            tier = 2 if plat else 0
        else:
            tier = 9
        q = (a.get("quant") or "").strip().lower()
        return (tier, QUANT_ORDER.get(q, 3), -int(a.get("id") or 0))

    best = sorted(items, key=_rank)[0]
    if _rank(best)[0] >= 9:
        return None
    return best


def latest_artifact(kind: str, format: str, platform: str = "",
                    quant: str | None = None) -> dict | None:
    """按当前活跃源版本查找匹配产物；没有活跃源版本时返回 None。"""
    model = latest_model(kind, platform=platform)
    if not model:
        return None
    return find_artifact(model["version"], kind, format, platform=platform, quant=quant)


def artifact_to_model_payload(artifact: dict, meta: dict | None = None) -> dict:
    """把 artifact 记录整理为下发给客户端的 model 结构。"""
    src = get_model(artifact.get("source_version") or "")
    kind = artifact.get("kind") or (src or {}).get("kind") or ""
    version = artifact.get("source_version") or ""
    plat = artifact.get("platform") or "generic"
    quant_tag = artifact.get("quant") or ""
    # 展示用版本名去掉源权重扩展名，避免出现 det-xxx.pt-rk3568-int8 这类双后缀
    base_ver = version
    for ext in (".pt", ".pth"):
        if base_ver.lower().endswith(ext):
            base_ver = base_ver[: -len(ext)]
            break
    ver_name = base_ver
    if plat and plat != "generic":
        ver_name = f"{base_ver}-{plat}"
        if quant_tag:
            ver_name = f"{ver_name}-{quant_tag}"
    elif quant_tag:
        ver_name = f"{base_ver}-{quant_tag}"
    payload = {
        "id": artifact.get("id"),
        "version": ver_name,
        "source_version": version,
        "kind": kind,
        "format": artifact.get("format") or "",
        "platform": plat,
        "quant": quant_tag,
        "sha256": artifact.get("sha256") or "",
        "size": int(artifact.get("size") or 0),
        "created_at": artifact.get("created_at"),
        "download_url": artifact.get("download_url") or "",
        "meta_url": artifact.get("meta_url") or "",
    }
    if meta is not None:
        payload["meta"] = meta
    return payload


# ---------- 设备缺失模型请求 ----------

def record_model_request(kind: str, platform: str = "", format: str = "",
                         backend: str = "", accelerator: str = "",
                         device_id: str = "", client_ip: str = "",
                         reason: str = "") -> dict:
    """记录一次客户端拉取模型但服务端无匹配产物的请求（用于提示管理员补充产物）。"""
    ts = time.time()
    # 客户端未带 device_id 时用来源 IP 归并，避免所有匿名设备挤在同一条记录里
    dev = (device_id or client_ip or "").strip()[:64]
    k = (kind or "").strip().lower()
    plat = (platform or "").strip().lower()
    fmt = (format or "").strip().lower()
    with _conn() as conn:
        conn.execute(
            """INSERT INTO model_requests
                   (device_id, kind, platform, format, backend, accelerator, client_ip, reason, count, created_at, last_seen, resolved)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 0)
               ON CONFLICT(device_id, kind, platform, format) DO UPDATE SET
                   backend = excluded.backend,
                   accelerator = excluded.accelerator,
                   client_ip = excluded.client_ip,
                   reason = excluded.reason,
                   count = model_requests.count + 1,
                   last_seen = excluded.last_seen,
                   resolved = 0""",
            (dev, k, plat, fmt, backend or "", accelerator or "", client_ip or "", reason or "", ts, ts),
        )
        row = conn.execute(
            "SELECT * FROM model_requests WHERE device_id = ? AND kind = ? AND platform = ? AND format = ?",
            (dev, k, plat, fmt),
        ).fetchone()
    return dict(row)  # type: ignore[arg-type]


def list_model_requests(include_resolved: bool = False, limit: int = 200) -> list[dict]:
    sql = "SELECT * FROM model_requests"
    if not include_resolved:
        sql += " WHERE resolved = 0"
    sql += " ORDER BY last_seen DESC LIMIT ?"
    with _conn() as conn:
        rows = conn.execute(sql, [int(limit)]).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["resolved"] = bool(item.get("resolved"))
        out.append(item)
    return out


def resolve_model_requests(kind: str, format: str, platform: str = "", quant: str = "",
                           request_id: int | None = None) -> int:
    """把已发布产物可满足的缺失请求标记为已解决；指定 request_id 时只处理该条。"""
    if request_id is not None:
        with _conn() as conn:
            cur = conn.execute(
                "UPDATE model_requests SET resolved = 1 WHERE id = ?", (int(request_id),)
            )
            return cur.rowcount
    kind = (kind or "").strip().lower()
    fmt = (format or "").strip().lower()
    plat = (platform or "").strip().lower()
    if plat in ("", "any"):
        plat = "generic"
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM model_requests WHERE resolved = 0 AND kind = ? AND format = ?",
            (kind, fmt),
        ).fetchall()
        ids: list[int] = []
        for r in rows:
            rp = (r["platform"] or "").strip().lower()
            if rp in ("", "any"):
                rp = "generic"
            ok = False
            if plat == "generic":
                ok = True
            elif rp == "generic":
                ok = True
            elif rp == plat or rp in PLATFORM_COMPAT.get(plat, ()) or plat in PLATFORM_COMPAT.get(rp, ()):
                ok = True
            if ok:
                ids.append(int(r["id"]))
        for rid in ids:
            conn.execute("UPDATE model_requests SET resolved = 1 WHERE id = ?", (rid,))
        return len(ids)


def delete_model_request(request_id: int) -> bool:
    with _conn() as conn:
        cur = conn.execute("DELETE FROM model_requests WHERE id = ?", (int(request_id),))
    return cur.rowcount > 0


# ---------- 设备模型一致性 ----------

def _device_model_format(item: dict) -> str:
    fmt = (item.get("format") or "").strip().lower()
    if fmt:
        return fmt
    name = (item.get("model_name") or "").lower()
    for ext, f in ((".rknn", "rknn"), (".onnx", "onnx"), (".engine", "engine"), (".pth", "pth"), (".pt", "pt")):
        if name.endswith(ext):
            return f.lstrip(".")
    return ""


def expected_device_model(item: dict, active: dict[str, dict],
                          dev_info: dict[str, dict]) -> dict | None:
    """计算某条设备模型上报在云端「应得」的模型（版本 / sha256 / 格式 / 平台）。

    - 设备带 platform/format 时按 (kind, platform, format) 找匹配产物，避免 RKNN 设备
      与全局 .pt 源权重比较而误报；
    - 旧客户端（无 format/platform）仍按同类型激活源权重比较；
    - 云端没有活跃源版本或找不到匹配产物时返回 None。
    """
    info = dev_info.get(item["device_id"]) or {}
    fmt = _device_model_format(item)
    plat = (item.get("platform") or info.get("platform") or "").strip().lower()
    # 按设备平台路由到该平台应得的激活源模型（平台专用优先，其次通用模型）
    src = latest_model(item["kind"], platform=plat)
    if not src:
        return None
    if fmt in PT_FORMATS or fmt == "":
        # 源权重格式：仅当平台为通用/桌面（空、generic、any、x86_64、arm64）时才应比对 .pt
        if plat in ("", "generic", "any", "x86_64", "amd64", "arm64", "aarch64"):
            return {
                "version": src["version"],
                "sha256": src.get("sha256") or "",
                "format": (Path(str(src.get("path") or "")).suffix.lower().lstrip(".") or "pt"),
                "platform": plat or "generic",
                "quant": "",
            }
        return None
    art = find_artifact(src["version"], item["kind"], fmt, platform=plat)
    if not art or not art.get("sha256"):
        return None
    payload = artifact_to_model_payload(art)
    return {
        "version": payload.get("version") or art["source_version"],
        "sha256": art["sha256"],
        "format": art["format"],
        "platform": art["platform"],
        "quant": art.get("quant") or "",
        "artifact_id": art["id"],
    }


def annotate_device_models(items: list[dict]) -> list[dict]:
    """给设备模型记录附加 expected（云端应得产物），供页面直接展示比对结果。"""
    active: dict[str, dict] = {}
    for kind in ("det", "pdet", "rec"):
        model = latest_model(kind)
        if model:
            active[kind] = model
    dev_info = list_devices_info()
    for item in items:
        item["expected"] = expected_device_model(item, active, dev_info)
    return items


def device_model_mismatch() -> list[dict]:
    """列出设备上报的模型 sha256 与云端「该设备应得产物」不一致的项。

    云端没有活跃源版本、或找不到匹配产物、或任一 sha256 为空时跳过该项。
    """
    active: dict[str, dict] = {}
    for kind in ("det", "pdet", "rec"):
        model = latest_model(kind)
        if model and model.get("sha256"):
            active[kind] = model
    dev_info = list_devices_info()
    out: list[dict] = []
    for item in list_device_models():
        if not item["sha256"]:
            continue
        cloud = expected_device_model(item, active, dev_info)
        if not cloud or item["sha256"] == cloud["sha256"]:
            continue
        info = dev_info.get(item["device_id"]) or {}
        out.append({
            "device_id": item["device_id"],
            "kind": item["kind"],
            "device_sha": item["sha256"],
            "device_model": item["model_name"],
            "device_platform": (item.get("platform") or info.get("platform") or "").strip().lower(),
            "device_format": _device_model_format(item),
            "cloud_sha": cloud["sha256"],
            "cloud_version": cloud["version"],
            "cloud_format": cloud.get("format") or "",
            "cloud_platform": cloud.get("platform") or "",
            "cloud_quant": cloud.get("quant") or "",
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
