"""Stage S of a job: train SynthER on the real target data of one (task, seed), sample synthetic target
transitions, save them as code/data/<name>.npz, and write diagnostics (descriptive only, nothing feeds back):
  * memorisation: distance of synthetic rows to their nearest real row vs the leave-one-out nearest-neighbour
    distance among real rows (normalised diffusion space);
  * dynamics fidelity: synthetic (s, a) replayed in the target simulator (root x = 0), RMS error of s' in units of
    the real next-state std, reward error, terminal agreement; the same check on recorded real transitions gives
    the floor of the check itself;
  * basic statistics (reward / terminal rates, fraction of actions clipped to [-1, 1]).
usage: python worker_synther.py <spec.json>
"""
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    spec_job = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    out = Path(spec_job['output'])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ca_common import scrub, write_json
    out.mkdir(parents=True, exist_ok=True)
    try:
        result = run(spec_job, out)
        write_json(out / 'COMPLETED.json', result)
    except BaseException:
        write_json(out / 'FAILED.json', dict(time=time.time(), run=spec_job['id'], traceback=scrub(traceback.format_exc())))
        print(scrub(traceback.format_exc()), flush=True)
        sys.exit(1)


def run(job, out):
    import numpy as np
    import torch
    import ca_data
    import ca_env
    import ca_synther
    from ca_common import OUT, array_sha256, rel, sha256_file, write_json

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = job.get('device', 'cuda')
    if device == 'cuda':
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'expected exactly one visible GPU'
    seed = int(job['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = time.monotonic()

    spec = ca_data.load_spec()
    task = ca_data.task_of(spec, job['task'])
    robot = spec['robots'][task['robot']]
    sd, ad = int(robot['state_dim']), int(robot['action_dim'])
    tp = ca_data.target_path(spec, task)
    assert sha256_file(tp) == task['target_sha256'], 'target file SHA-256 mismatch'
    raw = ca_data.read_h5(tp)
    tar = ca_data.target_from_raw(raw)
    assert array_sha256(ca_data.sas(tar)) == task['target_sas_sha256'], 'target [s,a,s\'] digest'
    x = ca_synther.inputs_of(tar)
    assert x.shape == (task['target_rows'], 2 * sd + ad + 2)

    def progress(step):
        write_json(out / 'progress.json', dict(stage='train', step=step, total=int(job['steps']),
                                               elapsed=time.monotonic() - started, time=time.time()))

    model, ema, loss_log = ca_synther.train(x, device, steps=int(job['steps']), batch=int(job['batch']), lr=float(job['lr']),
                                            width=int(job['width']), depth=int(job['depth']), progress=progress)
    train_seconds = time.monotonic() - started
    ckpt = Path(job['ckpt'])
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ema.ema_model.state_dict(), str(ckpt))

    t1 = time.monotonic()
    write_json(out / 'progress.json', dict(stage='sample', step=int(job['steps']), total=int(job['steps']), time=time.time()))
    samples = ca_synther.sample(ema.ema_model, int(job['num_samples']), int(job['sample_steps']), int(job['sample_batch']))
    syn, clip_frac = ca_synther.split(samples, sd, ad)
    sample_seconds = time.monotonic() - t1
    npz = Path(job['npz'])
    tmp = npz.with_name(npz.stem + '.part.npz')
    np.savez(str(tmp), **syn)
    os.replace(str(tmp), str(npz))
    npz_sha = sha256_file(npz)

    # ---------------------------------------------------------------- diagnostics (descriptive only)
    diag = dict(clipped_action_fraction=clip_frac,
                real=dict(reward_mean=float(tar['rewards'].mean()), reward_std=float(tar['rewards'].std()),
                          terminal_rate=float(np.mean(tar['terminals']))),
                synthetic=dict(reward_mean=float(syn['rewards'].mean()), reward_std=float(syn['rewards'].std()),
                               terminal_rate=float(np.mean(syn['terminals']))))
    try:
        rng = np.random.RandomState(seed + 7)
        m = min(int(job['diag']['memo_samples']), len(x))
        xr = torch.as_tensor(x, dtype=torch.float32, device=device)
        norm = model.normalizer
        sel = rng.choice(len(samples), m, replace=False)
        ys = ca_synther.inputs_of({k: v[sel] for k, v in syn.items()})
        a = norm.normalize(torch.as_tensor(ys, dtype=torch.float32, device=device))
        b = norm.normalize(xr)
        d_syn = ca_synther.nearest_distances(a, b)
        d_real = ca_synther.nearest_distances(b, b, exclude_self=True)
        med = float(np.median(d_real))
        diag['memorisation'] = dict(n=int(m), synthetic_nn_median=float(np.median(d_syn)), real_loo_nn_median=med,
                                    ratio=float(np.median(d_syn)) / med if med > 0 else None,
                                    near_copy_fraction=float(np.mean(d_syn < 0.1 * med)) if med > 0 else None)
    except Exception as e:  # diagnostics never fail the stage
        diag['memorisation'] = dict(error=repr(e)[:300])
    try:
        env = ca_env.make_env(spec, task)
        scale = tar['next_observations'].std(axis=0) + 1e-6
        rng = np.random.RandomState(seed + 11)
        k = int(job['diag']['sim_samples'])
        idx = rng.choice(len(samples), k, replace=False)
        diag['dynamics_synthetic'] = ca_env.dynamics_check(env, robot, syn['observations'][idx], syn['actions'][idx],
                                                           syn['rewards'][idx], syn['next_observations'][idx],
                                                           syn['terminals'][idx], scale)
        if 'next_observations' in raw:     # recorded real transitions: the floor of the check itself
            n = len(raw['rewards'])
            ok = np.ones(n, bool) if 'timeouts' not in raw else ~np.asarray(raw['timeouts']).reshape(-1).astype(bool)
            cand = np.flatnonzero(ok)
            ridx = rng.choice(cand, min(k, len(cand)), replace=False)
            diag['dynamics_real_recorded'] = ca_env.dynamics_check(
                env, robot, np.asarray(raw['observations'])[ridx], np.asarray(raw['actions'])[ridx],
                np.asarray(raw['rewards']).reshape(n, -1)[ridx, 0], np.asarray(raw['next_observations'])[ridx],
                np.asarray(raw['terminals']).reshape(n, -1)[ridx, 0], scale)
        env.close()
    except Exception as e:
        diag['dynamics_synthetic'] = dict(error=repr(e)[:300])

    result = dict(run=job['id'], task=job['task'], seed=seed, rows_real=int(len(x)), rows_synthetic=int(len(samples)),
                  npz=rel(npz), npz_sha256=npz_sha, ckpt=rel(ckpt), loss_log=loss_log, final_loss=loss_log[-1][1],
                  train_seconds=train_seconds, sample_seconds=sample_seconds, diagnostics=diag,
                  settings=dict((k, job[k]) for k in ('steps', 'batch', 'lr', 'width', 'depth', 'num_samples',
                                                      'sample_steps', 'sample_batch')),
                  gpu_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if device == 'cuda' else 0,
                  torch=torch.__version__, ended=time.time())
    write_json(OUT / 'synther' / (job['id'] + '.json'), {k: v for k, v in result.items()})
    return result


if __name__ == '__main__':
    main()
