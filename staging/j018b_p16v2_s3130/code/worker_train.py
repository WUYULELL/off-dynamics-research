"""Stage T of a job: one training run (task, seed, group) of OTDF or a variant; evaluates in the target environment.

Driver order and settings follow the project's OTDF runs (j014 otdf_worker.py), so the official group can be
compared seed by seed with j014 rho80: env first; official config; torch / numpy / cuda / random seeded with the run
seed (cudnn deterministic, deterministic algorithms, TF32 as torch 1.11 defaults); learner constructed; data loaded
and checked; official CVAE pre-training (10k steps, real target data only); then learner.train(source, target, 128)
for `steps` steps. Every evaluation saves and restores the python / numpy / torch / CUDA random states, so
evaluations do not change the training random stream. Last5 = mean of the last five evaluation means.
usage: python worker_train.py <spec.json>
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


class ScalarLog(object):
    """Stand-in for the tensorboard writer that the official train_vae expects."""

    def __init__(self):
        self.rows = []

    def add_scalar(self, tag, value, step):
        self.rows.append([tag, float(value), int(step)])


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    out = Path(job['output'])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ca_common import scrub, write_json
    out.mkdir(parents=True, exist_ok=True)
    try:
        result = run(job, out)
        write_json(out / 'COMPLETED.json', result)
    except BaseException:
        write_json(out / 'FAILED.json', dict(time=time.time(), run=job['id'], traceback=scrub(traceback.format_exc())))
        print(scrub(traceback.format_exc()), flush=True)
        sys.exit(1)


def run(job, out):
    import numpy as np
    import torch
    import ca_data
    import ca_env
    from ca_common import rel, sha256_file, write_json

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True      # torch 1.11 defaults (the official code leaves them unset)
    torch.backends.cudnn.allow_tf32 = True
    device = job.get('device', 'cuda')
    if device == 'cuda':
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'expected exactly one visible GPU'
    import ca_agent
    from ca_buffers import MixedTargetBuffer, SourceBuffer, TargetBuffer

    spec = ca_data.load_spec()
    task = ca_data.task_of(spec, job['task'])
    robot = spec['robots'][task['robot']]
    group = job['group']
    seed = int(job['seed'])

    # ---------------------------------------------------------------- environment (target only)
    env = ca_env.make_env(spec, task)

    # ---------------------------------------------------------------- official config (train_otdf.py updates)
    config = dict(task['otdf_config'])
    config['metric'] = 'cosine'
    config.update({'state_dim': int(robot['state_dim']), 'action_dim': int(robot['action_dim']), 'max_action': 1.0,
                   'weight': True, 'proportion': float(group['proportion']), 'noreg': False,
                   'reg_weight': float(task['reg_weight'])})
    assert config['batch_size'] == 128 and config['max_step'] == 1000000

    # ---------------------------------------------------------------- seed all (official order)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

    diag = dict(every=int(job['eval_every']), window=int(job.get('diag_window', 1000)))   # read-only policy diagnostics
    agent = ca_agent.make_agent(group, config, device, diag=diag)
    nets = dict(q=agent.q_funcs, target_q=agent.target_q_funcs, v=agent.v_func, actor=agent.policy, vae=agent.vae_policy)

    def digest():
        h = hashlib.sha256()
        for net in nets.values():
            for value in net.state_dict().values():
                h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def qv_digest():
        """Hash of the critics and the value net only (OTDF-VQ must match otdf_v2 here)."""
        h = hashlib.sha256()
        for net in (agent.q_funcs, agent.target_q_funcs, agent.v_func):
            for value in net.state_dict().values():
                h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def finite():
        return all(bool(torch.isfinite(p).all()) for net in nets.values() for p in net.parameters())

    init_digest = digest()

    # ---------------------------------------------------------------- data
    t0 = time.monotonic()
    src, tar, cost, _, data_info = ca_data.load_task(spec, task, check_files=bool(job.get('check_files', True)))
    src_buf = SourceBuffer(src, cost, device)
    tar_real = TargetBuffer(tar, device)
    tar_train = tar_real
    synth_info = None
    if group.get('synth'):
        npz = Path(job['synth_npz'])
        assert sha256_file(npz) == job['synth_sha256'], 'synthetic data file changed'
        with np.load(str(npz)) as z:
            syn = {k: z[k] for k in ('observations', 'actions', 'next_observations', 'rewards', 'terminals')}
        tar_train = MixedTargetBuffer(tar, syn, float(group['synth']['ratio']), device)
        synth_info = dict(file=rel(npz), rows=int(len(syn['rewards'])), ratio=float(group['synth']['ratio']))
        del syn
    del src, tar
    load_seconds = time.monotonic() - t0
    write_json(out / 'config.json', dict(job=job, otdf_config=config, data=data_info, synth=synth_info,
                                         initialization_sha256=init_digest, learner=type(agent).__name__,
                                         torch=torch.__version__, numpy=np.__version__, load_seconds=load_seconds))

    # ---------------------------------------------------------------- official CVAE pre-training (real target data)
    started = time.monotonic()
    log = ScalarLog()
    agent.train_vae(tar_real, config['batch_size'], log)
    vae_seconds = time.monotonic() - started

    # ---------------------------------------------------------------- training + evaluation
    steps, every = int(job['steps']), int(job['eval_every'])
    episodes, save_last = int(job['eval_episodes']), int(job.get('save_last', 5))
    eval_max_steps = int(job.get('eval_max_steps', 1000))
    seeds = ca_env.eval_seeds(seed, job['seed_origin'], episodes)
    points = list(range(every, steps + 1, every))
    save_points = set(points[-save_last:]) if save_last > 0 else set()
    model_dir = out / 'models'

    def act(state):
        return agent.select_action(state)

    def evaluate(step):
        saved = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                 torch.cuda.get_rng_state_all() if device == 'cuda' else None)
        t = time.monotonic()
        try:
            returns, lengths = ca_env.run_episodes(env, act, seeds, eval_max_steps)
        finally:
            random.setstate(saved[0])
            np.random.set_state(saved[1])
            torch.set_rng_state(saved[2])
            if saved[3] is not None:
                torch.cuda.set_rng_state_all(saved[3])
        scores = ca_env.normalise(returns, task)
        e = dict(step=step, raw_returns=returns, scores=scores, mean=sum(scores) / len(scores), episode_lengths=lengths,
                 env_seeds=seeds, seconds=time.monotonic() - t)
        if hasattr(agent, 'ct_stats'):
            e['coteach'] = agent.ct_stats()
        if hasattr(agent, 'diag_flush'):
            e['policy_diag'] = agent.diag_flush()
        e['qv_sha256'] = qv_digest()
        return e

    curve, ct_curve, diag_curve, qv_curve = [], [], [], []
    eval_seconds, saved_models, marks = 0.0, [], []
    train_started = time.monotonic()
    try:
        for t in range(steps):
            agent.train(src_buf, tar_train, config['batch_size'], None)
            step = t + 1
            if step % 1000 == 0 or step == steps:
                assert finite(), 'non-finite parameters at step %d' % step
                marks.append([step, time.monotonic() - train_started, eval_seconds])
                write_json(out / 'progress.json', dict(step=step, total=steps, elapsed=time.monotonic() - started,
                                                       eval_seconds=eval_seconds, time=time.time(), pid=os.getpid()))
            if step % every == 0:
                e = evaluate(step)
                eval_seconds += e['seconds']
                write_json(out / ('eval_%07d.json' % step), e)
                curve.append([step, e['mean'], sum(e['episode_lengths']) / len(e['episode_lengths'])])
                if e.get('coteach'):
                    ct_curve.append(e['coteach'])
                if e.get('policy_diag'):
                    diag_curve.append(e['policy_diag'])
                qv_curve.append([step, e['qv_sha256']])
                if step in save_points:
                    model_dir.mkdir(parents=True, exist_ok=True)
                    path = model_dir / ('actor_step_%07d.pt' % step)
                    torch.save(agent.policy.state_dict(), str(path))
                    saved_models.append(dict(step=step, path=rel(path), sha256=sha256_file(path)))
    finally:
        env.close()
    assert len(curve) == len(points), 'missing evaluation points'
    last = curve[-5:]
    last5 = sum(c[1] for c in last) / len(last)
    assert math.isfinite(last5)
    speed = None
    if len(marks) >= 2:
        (s0, w0, e0), (s1, w1, e1) = marks[0], marks[-1]
        if (w1 - e1) - (w0 - e0) > 0:
            speed = (s1 - s0) / ((w1 - e1) - (w0 - e0))
    return dict(run=job['id'], task=job['task'], group=group['name'], seed=seed, steps=steps, last5=last5,
                final=curve[-1][1], best_point=max(c[1] for c in curve), curve=curve, coteach=ct_curve or None,
                last5_points=[c[0] for c in last], length_mean_last5=sum(c[2] for c in last) / len(last),
                learner=type(agent).__name__, synth=synth_info, finite=finite(), saved_models=saved_models,
                initialization_sha256=init_digest, final_sha256=digest(), load_seconds=load_seconds,
                policy_diag=diag_curve or None, qv_digests=qv_curve, final_qv_sha256=qv_digest(),
                vae_seconds=vae_seconds, eval_seconds=eval_seconds, train_steps_per_second=speed,
                wall_seconds=time.monotonic() - started + load_seconds,
                vae_loss_last=[r for r in log.rows if r[0] == 'train/VAE loss'][-1:],
                gpu_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if device == 'cuda' else 0,
                ended=time.time())


if __name__ == '__main__':
    main()
