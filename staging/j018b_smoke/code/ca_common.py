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


# ----------------------------------------------------------------------------- policy diagnostics (j018b)
# Sums accumulated by ca_agent over the diagnostic window (the training steps just before an evaluation point).
# "src" / "tar" = rows that take part in the actor's advantage-weighted BC term; "unused" = source rows of the critic
# batch that the actor does not see (VQ: all of them; co-teaching: the rows not selected). w = min(exp(beta * A), 100).
DIAG_KEYS = ('steps', 'critic_rows', 'w_share_step', 'wbc_share_step',
             'src_rows', 'src_w', 'src_wbc', 'src_adv', 'src_bc', 'src_clamp',
             'tar_rows', 'tar_w', 'tar_wbc', 'tar_adv', 'tar_bc', 'tar_clamp',
             'unused_rows', 'unused_w', 'unused_adv', 'unused_clamp')


def _ratio(a, b):
    return a / b if b > 0 else None


def finalize_diag(sums, step):
    """Turns the window sums (floats, keys DIAG_KEYS) into the recorded statistics. Shares are given two ways: the
    ratio of the window sums and the mean of the per-step ratios. They describe weights and weighted losses, not the
    gradient contribution of each domain."""
    s = dict((k, float(sums.get(k, 0.0))) for k in DIAG_KEYS)
    n = s['steps']
    if n <= 0:
        return None
    used = s['src_rows'] + s['tar_rows']
    return dict(
        step=int(step), window_steps=int(n),
        critic_rows_per_step=s['critic_rows'] / n,
        actor_src_rows_per_step=s['src_rows'] / n, actor_tar_rows_per_step=s['tar_rows'] / n,
        src_row_share=_ratio(s['src_rows'], used),
        w_share_src=_ratio(s['src_w'], s['src_w'] + s['tar_w']), w_share_src_stepmean=s['w_share_step'] / n,
        wbc_share_src=_ratio(s['src_wbc'], s['src_wbc'] + s['tar_wbc']), wbc_share_src_stepmean=s['wbc_share_step'] / n,
        adv_mean_src=_ratio(s['src_adv'], s['src_rows']), adv_mean_tar=_ratio(s['tar_adv'], s['tar_rows']),
        w_mean_src=_ratio(s['src_w'], s['src_rows']), w_mean_tar=_ratio(s['tar_w'], s['tar_rows']),
        clamp_frac_src=_ratio(s['src_clamp'], s['src_rows']), clamp_frac_tar=_ratio(s['tar_clamp'], s['tar_rows']),
        bc_mean_src=_ratio(s['src_bc'], s['src_rows']), bc_mean_tar=_ratio(s['tar_bc'], s['tar_rows']),
        unused_src_rows_per_step=s['unused_rows'] / n,
        unused_adv_mean_src=_ratio(s['unused_adv'], s['unused_rows']),
        unused_w_mean_src=_ratio(s['unused_w'], s['unused_rows']),
        unused_clamp_frac_src=_ratio(s['unused_clamp'], s['unused_rows']))


def mean_of_records(records, last=10):
    """Mean of every numeric field over the last `last` diagnostic records (None-safe)."""
    recs = [r for r in (records or []) if r][-last:]
    if not recs:
        return None
    out = dict(records=len(recs), first_step=recs[0].get('step'), last_step=recs[-1].get('step'))
    for k in recs[-1]:
        if k in ('step', 'window_steps'):
            continue
        v = [r[k] for r in recs if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
        out[k] = sum(v) / len(v) if v else None
    return out
