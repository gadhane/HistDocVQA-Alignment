"""Stable identities, atomic files, reproducible source splits and statistics."""
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
import numpy as np

LOG = logging.getLogger("histalign")

def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, default=str)

def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()

def filehash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic(path, data):
    """Rename on the same filesystem so interrupted writes never look complete."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def clean_json(x):
    if isinstance(x, dict): return {str(k): clean_json(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [clean_json(v) for v in x]
    if isinstance(x, np.generic): return clean_json(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x

def write_json(path, obj):
    atomic(path, json.dumps(clean_json(obj), indent=2, ensure_ascii=False, default=str, allow_nan=False).encode())

def read_json(path):
    return json.loads(Path(path).read_text())

def write_jsonl(path, rows):
    atomic(path, ("\n".join(canonical(r) for r in rows)+"\n").encode())

def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]

def source_split(source, seed):
    # Separate gallery from exploration, development and untouched confirmation.
    v = int(digest([seed, source])[:12], 16) / 16**12
    return "gallery" if v < .30 else "explore" if v < .50 else "dev" if v < .70 else "test"

def bootstrap(values, groups, fn=np.mean, repeats=300, seed=42):
    """Cluster bootstrap: sample whole source documents, not questions."""
    values, groups = np.asarray(values), np.asarray(groups)
    keys = np.unique(groups); blocks = [np.flatnonzero(groups == g) for g in keys]
    if len(keys) < 2: return [float('nan')]*2
    rng = np.random.default_rng(seed); draws=[]
    for _ in range(repeats):
        idx = np.concatenate([blocks[i] for i in rng.integers(len(keys), size=len(keys))])
        v = fn(values[idx])
        if np.isfinite(v): draws.append(v)
    return np.quantile(draws, [.025,.975]).tolist() if draws else [float('nan')]*2
