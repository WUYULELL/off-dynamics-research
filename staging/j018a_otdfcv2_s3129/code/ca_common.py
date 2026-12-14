"""Shared helpers for the combo-A jobs (OTDF + SynthER target upsampling + co-teaching source selection).

Standard library + numpy only, so every stage (and the local tests) can import it.
Python 3.8 compatible (server: conda env offdynamics38).
"""
import hashlib
import json
import math
import os
from pathlib import Path
import time

CODE = Path(__file__).resolve().parent          # ~/auto_jobs/<job>/code on the server
HOME = Path.home()
OUT = CODE / 'outputs'                          # the only directory the relay retrieves
DATA = CODE / 'data'                            # private data of this job (not retrieved)
RUNS = CODE / 'runs'                            # per-run working directories (large files stay here)

# Official OTDF file at upstream commit 92099c986af4761c80d56aa960cd1664e29cc102 (2026-11-23, Policy.bc_loss returns
# (B, 1), so the policy loss weights each row by its own exp-advantage); LF bytes exactly as upstream; checked before
# every import. combo_a (j013-j017) used 41e2e62, whose bc_loss returned (B,) and broadcast to (B, B).
OTDF_PY_SHA256 = '06a4c2fc522da045e6e422d163b325fa1f9e12d4ecf4d0fd0f8ca8384bf8a51c'


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def read_json(path):
    with open(str(path), 'r', encoding='utf-8') as f:
        return json.load(f)


def write_json(path, obj):
    """Atomic JSON write (tmp file + os.replace), so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp%d' % os.getpid())
    with open(str(tmp), 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
    os.replace(str(tmp), str(path))


def _json_default(x):
    try:
        import numpy as np
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    if isinstance(x, Path):
        return str(x)
    raise TypeError('not JSON serialisable: %r' % type(x))


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def array_sha256(a):
    """SHA-256 of the C-contiguous little-endian bytes of an array (same digest as the j013c manifests)."""
    import numpy as np
    a = np.asarray(a)
    if a.dtype.byteorder == '>':
        a = a.astype(a.dtype.newbyteorder('<'))
    return sha256_bytes(np.ascontiguousarray(a).tobytes())


def expand_home(p):
    """'~/x' -> $HOME/x (paths in tasks.json are written relative to the server home)."""
    p = str(p)
    if p.startswith('~/'):
        return HOME / p[2:]
    return Path(p)


def rel(path):
    """Path for printing: relative to the job's code folder or to ~, never an absolute home path."""
    path = Path(path)
    for base, prefix in ((CODE, ''), (HOME, '~/')):
        try:
            return prefix + str(path.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return path.name


def scrub(text):
    return str(text).replace(str(HOME), '~')


def mean_sd_se(values):
    """Mean, sample SD (ddof=1; 0 for one value) and SE of a list of floats."""
    v = [float(x) for x in values]
    n = len(v)
    if n == 0:
        return dict(n=0, mean=None, sd=None, se=None)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    return dict(n=n, mean=m, sd=sd, se=sd / math.sqrt(n) if n > 1 else 0.0)


def mem_available_bytes():
    """MemAvailable from /proc/meminfo (Linux); None elsewhere."""
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def tail(path, n=40):
    try:
        with open(str(path), 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
        return ''.join(lines[-n:])
    except OSError:
        return ''
