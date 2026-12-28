"""Bounded, read-only data ingestion and reproducible dataset versions."""

from __future__ import annotations
import csv
import hashlib
import io
import json
import re
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

MAX_BYTES = 50 * 1024**2
MAX_ROWS = 500_000
MAX_COLS = 250
MAX_MEMORY = 300 * 1024**2
EXTENSIONS = [
    "csv",
    "tsv",
    "txt",
    "xlsx",
    "xls",
    "json",
    "jsonl",
    "parquet",
    "sqlite",
    "sqlite3",
    "db",
]
ID_PATTERN = re.compile(
    r"(^|[^a-z0-9])(id|code|zip|postal|pincode|phone|mobile|account|invoice|index|sku|ssn)([^a-z0-9]|$)|(_id|_code|_no|_number)$",
    re.I,
)


def identifier(name):
    return bool(ID_PATTERN.search(str(name)) or re.search(r"(?:Id|ID|Code|Number|No)$", str(name)) or re.fullmatch(r"(?i)(?:unnamed:\s*\d+|level_0|vin|pan|aadhaar|isbn|iban|serial|reference|ref)", str(name).strip()))


def check_frame(df):
    if not len(df.columns) or df.empty:
        raise ValueError("No usable data rows or columns.")
    if (
        len(df) > MAX_ROWS
        or len(df.columns) > MAX_COLS
        or df.memory_usage(deep=True).sum() > MAX_MEMORY
    ):
        raise ValueError(
            "Dataset exceeds local processing limits (500k rows, 250 columns, 300 MB expanded). Split it first."
        )
    return df


def normalize_frame(df):
    df = df.copy()
    names, used = [], set()
    for i, col in enumerate(df.columns):
        base = str(col).strip() or f"column_{i+1}"
        name, n = base, 2
        while name in used:
            name, n = f"{base}_{n}", n + 1
        used.add(name)
        names.append(name)
    df.columns = names
    for col in df:
        s = df[col]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            if s.map(lambda x: isinstance(x, (list, dict, tuple, set))).any():
                s = s.map(
                    lambda x: (
                        json.dumps(x, ensure_ascii=False, default=str)
                        if isinstance(x, (list, dict, tuple))
                        else str(x) if isinstance(x, set) else x
                    )
                )
            s = s.astype("string")
            nonempty = s.dropna().str.strip()
            nonempty = nonempty[nonempty.ne("")]
            if identifier(col) or nonempty.str.match(r"^0\d+$").any() or nonempty.str.fullmatch(r"[+-]?\d{16,}").any():
                df[col] = s
            elif (
                len(nonempty)
                and nonempty.str.len().max() <= 15
                and nonempty.str.match(
                    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
                ).all()
                and not s.fillna("").str.strip().eq("").any()
            ):
                df[col] = pd.to_numeric(s, errors="raise")
            else:
                df[col] = s
        elif identifier(col):
            df[col] = s.astype("string")
        elif pd.api.types.is_numeric_dtype(s):
            df[col] = s.replace([np.inf, -np.inf], np.nan)
    return check_frame(df.reset_index(drop=True))


def _sqlite(raw, table=None):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "uploaded.db"
        p.write_bytes(raw)
        with sqlite3.connect(
            p.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        ) as con:
            con.execute("PRAGMA query_only=ON")
            names = [
                r[0]
                for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            if table is None:
                return names
            if table not in names:
                raise ValueError("Unknown table.")
            quoted = '"' + table.replace('"', '""') + '"'
            return pd.read_sql_query(f"SELECT * FROM {quoted} LIMIT {MAX_ROWS+1}", con)


def sources(name, raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("File exceeds 50 MB.")
    ext = Path(name).suffix.lower().lstrip(".")
    if ext in ("xlsx", "xls"):
        with pd.ExcelFile(io.BytesIO(raw)) as book:
            return book.sheet_names
    if ext in ("db", "sqlite", "sqlite3"):
        return _sqlite(raw)
    return [None]


def load(name, raw, source=None):
    if len(raw) > MAX_BYTES:
        raise ValueError("File exceeds 50 MB.")
    ext = Path(name).suffix.lower().lstrip(".")
    meta = {
        "file": name,
        "format": ext,
        "source": source,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }
    if ext in ("csv", "tsv", "txt"):
        enc = "utf-8-sig"
        try:
            decoded = raw.decode(enc)
        except UnicodeDecodeError:
            enc = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "cp1252"
            try:
                decoded = raw.decode(enc)
            except UnicodeDecodeError:
                enc = "latin-1"
                decoded = raw.decode(enc)
        try:
            sep = csv.Sniffer().sniff(decoded[:65536], delimiters=",;\t|").delimiter
        except csv.Error:
            sep = "\t" if ext == "tsv" else ","
        df = pd.read_csv(
            io.StringIO(decoded),
            sep=sep,
            dtype="string",
            keep_default_na=False,
            nrows=MAX_ROWS + 1,
            on_bad_lines="error",
        )
        meta.update(encoding=enc, delimiter=repr(sep))
    elif ext in ("xlsx", "xls"):
        with pd.ExcelFile(io.BytesIO(raw)) as book:
            sheet = source or book.sheet_names[0]
            df = pd.read_excel(
                book,
                sheet_name=sheet,
                dtype=object,
                keep_default_na=False,
                nrows=MAX_ROWS + 1,
            )
            meta["source"] = sheet
    elif ext in ("json", "jsonl"):
        df = pd.read_json(
            io.BytesIO(raw), lines=ext == "jsonl", dtype=False, convert_dates=False
        )
    elif ext == "parquet":
        df = pd.read_parquet(io.BytesIO(raw))
    elif ext in ("db", "sqlite", "sqlite3"):
        tables = _sqlite(raw)
        if not tables:
            raise ValueError("No tables in database.")
        meta["source"] = source or tables[0]
        df = _sqlite(raw, meta["source"])
    else:
        raise ValueError("Unsupported file type.")
    return normalize_frame(df), meta


@dataclass
class Dataset:
    name: str
    raw_bytes: bytes
    raw: pd.DataFrame
    metadata: dict
    versions: list = field(default_factory=list)
    revision: int = 0

    @property
    def current(self):
        return self.versions[-1][0] if self.versions else self.raw

    @property
    def version(self):
        return self.revision

    def commit(self, df, log):
        check_frame(df)
        self.versions.append((df.copy(deep=True), log))
        self.revision += 1
        # Keep at most 3 cleaned checkpoints; raw is always available.
        if len(self.versions) > 3:
            self.versions.pop(0)

    def undo(self):
        if self.versions:
            self.versions.pop()
            self.revision += 1

    def reset(self):
        self.versions.clear()
        self.revision += 1


def spreadsheet_safe_frame(df):
    """Copy and escape spreadsheet formula text without re-inferring data."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string", "category"]):
        out[col] = (
            out[col]
            .astype("string")
            .map(
                lambda x: (
                    "'" + x
                    if isinstance(x, str)
                    and (x.startswith(("\t","\r","\n")) or x.lstrip().startswith(("=", "+", "-", "@")))
                    else x
                )
            )
        )
    out.columns = [
        (
            "'" + str(c)
            if str(c).startswith(("\t","\r","\n")) or str(c).lstrip().startswith(("=", "+", "-", "@"))
            else str(c)
        )
        for c in out.columns
    ]
    return out

def safe_csv(df):
    """Spreadsheet-safe CSV; download original bytes for exact original content."""
    return spreadsheet_safe_frame(df).to_csv(index=False).encode("utf-8-sig")


def demo():
    rng = np.random.default_rng(42)
    n = 720
    date = pd.date_range("2025-01-01", periods=n, freq="D")
    region = rng.choice(["West", "North", "South", "East"], n)
    category = rng.choice(["Electronics", "Home", "Fashion", "Office"], n)
    units = rng.integers(1, 15, n)
    price = rng.uniform(200, 1800, n).round(2)
    revenue = (units * price * (1 + np.sin(np.arange(n) / 45) * 0.12)).round(2)
    df = pd.DataFrame(
        {
            "order_id": [f"{i:06d}" for i in range(n)],
            "date": date,
            "region": region,
            "category": category,
            "units": units,
            "unit_price": price,
            "revenue": revenue,
            "profit": (revenue * 0.24 - rng.uniform(0, 150, n)).round(2),
            "returned": rng.choice(["Yes", "No"], n, p=[0.12, 0.88]),
        }
    )
    df.loc[[4, 42], "region"] = ""
    df.loc[[11, 87], "unit_price"] = np.nan
    df.loc[100, "units"] = 200
    df = pd.concat([df, df.iloc[[22, 43, 61]]], ignore_index=True)
    raw = df.to_csv(index=False).encode()
    f, meta = load("demo_sales.csv", raw)
    return Dataset("Demo sales (synthetic)", raw, f, meta)
