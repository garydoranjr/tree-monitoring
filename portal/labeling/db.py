"""SQLite store for the local portal: the labeling tables and the users.

The tables mirror the hosted design (docs/active_learning_labeling_design.md,
"Data model"), so the same API can later sit on DynamoDB. Labels and outlines
are append-only: a new save adds a row and retires the previous one, it never
overwrites it. (Reverting an outline is the exception: it removes the tool's
versions for that crown and flight.)
"""
import sqlite3
from pathlib import Path

# Imagery (about 49 GB of COGs) lives on the data volume. The database stays
# on the local disk: it is small, and queries stall when it shares a busy
# external drive.
DATA_DIR = Path('/Volumes/Earth03/flower/portal')
DB_PATH = Path(__file__).resolve().parents[1] / 'data' / 'portal.db'

SCHEMA = """
CREATE TABLE IF NOT EXISTS crowns (
    crown_id TEXT PRIMARY KEY,          -- STRI GlobalID
    tag INTEGER,                        -- ForestGEO stem tag
    tag_shared INTEGER NOT NULL,        -- 1 when another crown has the tag
    latin TEXT,
    x REAL, y REAL,                     -- centroid, EPSG:32617
    holdout INTEGER NOT NULL            -- 1 in the eastern-20% test split
);
CREATE TABLE IF NOT EXISTS mosaics (
    date TEXT PRIMARY KEY,              -- YYYY-MM-DD
    sensor TEXT NOT NULL                -- phantom | mavic
);
CREATE TABLE IF NOT EXISTS outlines (
    id INTEGER PRIMARY KEY,
    crown_id TEXT NOT NULL,
    date TEXT NOT NULL,
    version INTEGER NOT NULL,           -- 0 is the imported outline
    source TEXT NOT NULL,               -- stri | edited | confirmed
    user TEXT,
    coords TEXT NOT NULL,               -- JSON exterior ring [[x, y], ...]
    stri_score REAL, stri_iou REAL,
    created_at TEXT NOT NULL,
    UNIQUE (crown_id, date, version)
);
CREATE INDEX IF NOT EXISTS outlines_date ON outlines (date, crown_id);
CREATE TABLE IF NOT EXISTS labels (
    id INTEGER PRIMARY KEY,
    crown_id TEXT NOT NULL,
    date TEXT NOT NULL,
    user TEXT NOT NULL,
    source TEXT NOT NULL,               -- tool | vicente_20260618 | paulino_202610
    is_flowering TEXT,                  -- yes | maybe | no
    flowering_intensity REAL,
    leafing REAL,                       -- percent of the crown in leaf
    segmentation TEXT,                  -- good | okay | bad | other
    not_visible INTEGER NOT NULL DEFAULT 0,
    dead INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    seconds REAL,                       -- time spent on the task
    superseded INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS labels_crown ON labels (crown_id, date);
CREATE TABLE IF NOT EXISTS predictions (
    crown_id TEXT NOT NULL,
    date TEXT NOT NULL,
    model TEXT NOT NULL,
    p_flower REAL, p_decid REAL,
    PRIMARY KEY (crown_id, date, model)
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY,
    queue TEXT NOT NULL,                -- events | outlines | review
    crown_id TEXT NOT NULL,
    date TEXT NOT NULL,
    reason TEXT NOT NULL,
    priority INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',  -- open | done | skipped
    lease_user TEXT, lease_expires TEXT,
    done_by TEXT, done_at TEXT
);
CREATE INDEX IF NOT EXISTS tasks_open ON tasks (queue, status, priority);
CREATE TABLE IF NOT EXISTS users (
    name TEXT PRIMARY KEY,
    role TEXT NOT NULL DEFAULT 'labeler',  -- labeler | reviewer | admin
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def connect(path):
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA foreign_keys=ON')
    return con


def init(path):
    con = connect(path)
    con.executescript(SCHEMA)
    return con


# The outline in force for a crown on a date is the newest version at the
# latest flight on or before that date. Mavic flights have no outlines of
# their own, so they inherit the last phantom outline until someone edits one.
EFFECTIVE_OUTLINES = """
SELECT o.crown_id, o.date AS outline_date, o.version, o.source, o.coords,
       o.stri_score, o.stri_iou
FROM outlines o
JOIN (SELECT crown_id, MAX(date) AS d FROM outlines
      WHERE date <= :date GROUP BY crown_id) m
  ON o.crown_id = m.crown_id AND o.date = m.d
WHERE o.version = (SELECT MAX(version) FROM outlines
                   WHERE crown_id = o.crown_id AND date = o.date)
"""
