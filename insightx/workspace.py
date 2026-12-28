"""Portable versioned project snapshot, explicit export/import only."""

from __future__ import annotations
import io
import json
import zipfile
import hashlib
import pandas as pd
from .data import Dataset, check_frame, MAX_BYTES, MAX_MEMORY


def pack(ds):
    meta = {
        "snapshot_version": 1,
        "name": ds.name,
        "metadata": ds.metadata,
        "revision": ds.revision,
        "logs": [log for _, log in ds.versions],
        "raw_columns": list(ds.raw.columns),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(meta, default=str, ensure_ascii=False))
        z.writestr("original.bin", ds.raw_bytes)
        for name, frame in [("raw.parquet", ds.raw)] + [
            (f"v{i}.parquet", v[0]) for i, v in enumerate(ds.versions)
        ]:
            b = io.BytesIO()
            frame.to_parquet(b, index=False)
            z.writestr(name, b.getvalue())
    result=buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(result)) as test:
        if sum(i.file_size for i in test.infolist())>MAX_MEMORY or len(result)>MAX_BYTES:
            raise ValueError("Snapshot exceeds restore limits; export current data instead.")
    return result


def unpack(blob):
    if len(blob) > MAX_BYTES:
        raise ValueError("Snapshot exceeds the 50 MB upload limit.")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if (
            len(names) > 6
            or len(set(names)) != len(names)
            or sum(i.file_size for i in infos) > MAX_MEMORY
        ):
            raise ValueError("Snapshot exceeds expanded size/member limits.")
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("snapshot_version") != 1:
            raise ValueError("Unknown snapshot version.")
        logs = manifest["logs"]
        if not isinstance(logs, list) or len(logs) > 3:
            raise ValueError("Invalid snapshot checkpoints.")
        expected = {"manifest.json", "original.bin", "raw.parquet"} | {
            f"v{i}.parquet" for i in range(len(logs))
        }
        if set(names) != expected:
            raise ValueError("Invalid snapshot members.")
        raw = z.read("original.bin")
        metadata = manifest["metadata"]
        if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != metadata.get(
            "sha256"
        ):
            raise ValueError("Original bytes hash mismatch.")

        def read(n):
            frame = pd.read_parquet(io.BytesIO(z.read(n)))
            if not frame.columns.is_unique:
                raise ValueError("Invalid duplicate headers.")
            return check_frame(frame)

        orig = read("raw.parquet")
        if list(orig.columns) != manifest["raw_columns"]:
            raise ValueError("Raw schema mismatch.")
        return Dataset(
            str(manifest["name"]),
            raw,
            orig,
            metadata,
            [(read(f"v{i}.parquet"), log) for i, log in enumerate(logs)],
            int(manifest["revision"]),
        )
