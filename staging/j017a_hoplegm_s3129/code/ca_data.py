"""Data of one task: D4RL medium source, ODRL target (5k steps), and the official OTDF OT cost.

Every array is checked against the digests recorded by j013c (the run whose official OT costs we reuse), so the
source rows here are exactly the rows the cost file was computed for:
  * source: vectorised d4rl 1.1 qlearning_dataset(dataset=raw, terminate_on_end=False) for files with 'timeouts'
    (rows 0..N-2, next state = observations[i+1], rows with timeouts[i] skipped) -> [s, a, s'] SHA-256 must equal
    the j013c PREPARED_MANIFEST digest;
  * target: vectorised official OTDF call_tar_dataset loop (rows 0..N-2, next state = observations[i+1], no row
    skipped) -> [s, a, s'] SHA-256 must equal the j013c COST_MANIFEST digest;
  * cost: official-format hdf5 'cost' (= -sum_j Gamma_ij C_ij from the official solve_ot), file SHA-256 and length
    checked.
Target files that live in the ODRL zip are extracted once into code/data/ by the launcher (prepare_target).
"""
from pathlib import Path
import zipfile

import numpy as np

from ca_common import DATA, array_sha256, expand_home, read_json, rel, sha256_file, CODE


def load_spec():
    return read_json(CODE / 'tasks.json')


def task_of(spec, task_id):
    hits = [t for t in spec['tasks'] if t['id'] == task_id]
    assert len(hits) == 1, 'unknown task %s' % task_id
    return hits[0]


def read_h5(path):
    """hdf5 -> dict of arrays (same reading as the official get_keys loaders)."""
    import h5py
    out = {}

    def visit(name, item):
        if isinstance(item, h5py.Dataset):
            try:
                out[name] = item[:]
            except ValueError:
                out[name] = item[()]

    with h5py.File(str(path), 'r') as f:
        f.visititems(visit)
    return out


def source_from_raw(raw):
    """d4rl 1.1 qlearning_dataset(None, dataset=raw) for D4RL v2 files (which have 'timeouts'), vectorised."""
    rew = np.asarray(raw['rewards'])
    n = rew.shape[0]
    assert rew.ndim == 1, 'source rewards must be (N,)'
    assert 'timeouts' in raw, 'D4RL v2 source file without timeouts'
    timeouts = np.asarray(raw['timeouts']).reshape(-1)[:n - 1].astype(bool)
    idx = np.arange(n - 1)[~timeouts]
    obs = np.asarray(raw['observations'])
    return dict(observations=obs[idx].astype(np.float32),
                actions=np.asarray(raw['actions'])[idx].astype(np.float32),
                next_observations=obs[idx + 1].astype(np.float32),
                rewards=rew[idx].astype(np.float32),
                terminals=np.asarray(raw['terminals']).reshape(-1)[idx].astype(bool))


def target_from_raw(raw):
    """Official OTDF call_tar_dataset loop (rows 0..N-2, next = observations[i+1], nothing skipped), vectorised."""
    rew = np.asarray(raw['rewards'])
    n = rew.shape[0]
    obs = np.asarray(raw['observations'])
    r = rew.reshape(n, -1)[:n - 1, 0] if rew.ndim == 2 else rew[:n - 1]
    return dict(observations=obs[:n - 1].astype(np.float32),
                actions=np.asarray(raw['actions'])[:n - 1].astype(np.float32),
                next_observations=obs[1:n].astype(np.float32),
                rewards=r.astype(np.float32),
                terminals=np.asarray(raw['terminals']).reshape(n, -1)[:n - 1, 0].astype(bool))


def sas(ds):
    x = np.hstack([ds['observations'], ds['actions'], ds['next_observations']])
    assert x.dtype == np.float32
    return x


def source_path(spec, robot):
    return expand_home(spec['source'][robot]['path'])


def target_path(spec, task):
    """Location of the target hdf5 (ODRL zip entries are read from code/data/, see prepare_target)."""
    loc = task['target_location']
    if loc == 'odrl_extra_raw':
        return expand_home(spec['odrl_extra_raw_dir']) / task['target_file']
    if loc == 'odrl_zip':
        return DATA / task['target_file']
    raise ValueError('unsupported target location %s' % loc)


def prepare_target(spec, task):
    """Extract an ODRL-zip target file into code/data/ once (launcher only, before any worker starts)."""
    p = target_path(spec, task)
    if task['target_location'] == 'odrl_zip' and not p.is_file():
        archive = expand_home(spec['odrl_archive'])
        assert archive.is_file(), 'ODRL archive missing: %s' % rel(archive)
        DATA.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(archive)) as z:
            hits = [i for i in z.infolist() if Path(i.filename).name == task['target_file'] and '/raw/' in i.filename]
            assert len(hits) == 1, 'archive entry for %s: %d matches' % (task['target_file'], len(hits))
            tmp = p.with_name(p.name + '.part')
            tmp.write_bytes(z.read(hits[0]))
            tmp.replace(p)
    assert p.is_file(), 'target file missing: %s' % rel(p)
    got = sha256_file(p)
    assert got == task['target_sha256'], 'target SHA-256 mismatch for %s' % task['id']
    return p


def cost_path(spec, task):
    return expand_home(spec['cost_dir']) / task['cost_file']


def load_task(spec, task, check_files=True):
    """(source dict, target dict, cost float64 array, target raw dict, info) with every digest checked."""
    robot = spec['source'][task['robot']]
    sp = source_path(spec, task['robot'])
    tp = target_path(spec, task)
    cp = cost_path(spec, task)
    for p in (sp, tp, cp):
        assert p.is_file(), 'missing data file: %s' % rel(p)
    if check_files:
        assert sha256_file(sp) == robot['sha256'], 'source file SHA-256 mismatch (%s)' % task['robot']
        assert sha256_file(tp) == task['target_sha256'], 'target file SHA-256 mismatch (%s)' % task['id']
        assert sha256_file(cp) == task['cost_sha256'], 'cost file SHA-256 mismatch (%s)' % task['id']
    src = source_from_raw(read_h5(sp))
    tar_raw = read_h5(tp)
    tar = target_from_raw(tar_raw)
    assert len(src['observations']) == robot['rows'], 'source rows %d != %d' % (len(src['observations']), robot['rows'])
    assert array_sha256(sas(src)) == robot['sas_sha256'], 'source [s,a,s\'] differs from the rows the OT cost was computed on'
    assert len(tar['observations']) == task['target_rows'], 'target rows'
    assert array_sha256(sas(tar)) == task['target_sas_sha256'], 'target [s,a,s\'] differs from the OT-cost target'
    cost = np.asarray(read_h5(cp)['cost'], dtype=np.float64)
    assert cost.shape == (robot['rows'],) and np.isfinite(cost).all(), 'cost length / finiteness'
    info = dict(source_file=rel(sp), target_file=rel(tp), cost_file=rel(cp), source_rows=int(len(cost)),
                target_rows=int(len(tar['observations'])))
    return src, tar, cost, tar_raw, info
