"""Target environment (ODRL XML on gym 0.18.3 mujoco v3 classes), evaluation, and a simulator check for
synthetic transitions (diagnostic only; the method never sees simulator outputs).

Evaluation protocol of the project (j011-j014): 10 episodes every 10k steps, TimeLimit 1000, env.seed(500000 +
10 * (seed - seed_origin) + episode), deterministic (mean) action, normalised score (R - min) / (max - min) * 100.
"""
import math

import numpy as np

from ca_common import CODE, sha256_file


def make_env(spec, task):
    import gym
    robot = spec['robots'][task['robot']]
    xml = CODE / task['xml']
    assert sha256_file(xml) == task['xml_sha256'], 'XML hash mismatch for %s' % task['id']
    module = __import__(robot['env_module'], fromlist=[robot['env_class']])
    env = gym.wrappers.TimeLimit(getattr(module, robot['env_class'])(xml_file=str(xml)), max_episode_steps=1000)
    u = env.unwrapped
    assert u.frame_skip == 4 and abs(float(u.model.opt.timestep) - .002) < 1e-12, 'unexpected frame skip / timestep'
    assert env.observation_space.shape == (robot['state_dim'],) and env.action_space.shape == (robot['action_dim'],)
    assert float(env.action_space.high[0]) == 1.0
    return env


def eval_seeds(seed, seed_origin, episodes):
    return [500000 + 10 * (int(seed) - int(seed_origin)) + e for e in range(episodes)]


def run_episodes(env, act, seeds, max_steps=1000):
    """act(state ndarray) -> action ndarray. Returns raw returns and lengths."""
    returns, lengths = [], []
    for s in seeds:
        env.seed(int(s))
        state, done, ret, length = env.reset(), False, 0.0, 0
        while not done and length < max_steps:
            state, reward, done, _ = env.step(act(np.array(state)))
            ret += float(reward)
            length += 1
        assert math.isfinite(ret), 'non-finite evaluation return'
        returns.append(ret)
        lengths.append(length)
    return returns, lengths


def normalise(returns, task):
    lo, hi = float(task['score_min']), float(task['score_max'])
    return [(r - lo) / (hi - lo) * 100.0 for r in returns]


def simulator_step(env, robot, obs, act):
    """True target-env transition from an observation (root x set to 0; hopper/walker v3 drop it from the
    observation and the dynamics do not depend on it). Returns (next_obs, reward, done)."""
    u = env.unwrapped
    nq, nv = int(robot['nq']), int(robot['nv'])
    qpos = np.concatenate([[0.0], np.asarray(obs[:nq - 1], dtype=np.float64)])
    qvel = np.asarray(obs[nq - 1:nq - 1 + nv], dtype=np.float64)
    u.set_state(qpos, qvel)
    nxt, reward, done, _ = u.step(np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0))
    return np.asarray(nxt, dtype=np.float64), float(reward), bool(done)


def dynamics_check(env, robot, obs, act, rew, nxt, term, state_scale):
    """Compare given transitions with the simulator. Errors are RMS over state dims in units of state_scale."""
    errs, rerr, tagree = [], [], []
    for i in range(len(obs)):
        n2, r2, d2 = simulator_step(env, robot, obs[i], act[i])
        errs.append(float(np.sqrt(np.mean(((nxt[i] - n2) / state_scale) ** 2))))
        rerr.append(abs(float(rew[i]) - r2))
        tagree.append(float(bool(term[i]) == d2))
    errs = np.asarray(errs)
    return dict(n=int(len(errs)), state_rmse_median=float(np.median(errs)), state_rmse_mean=float(errs.mean()),
                state_rmse_p90=float(np.percentile(errs, 90)), reward_abs_err_median=float(np.median(rerr)),
                reward_abs_err_mean=float(np.mean(rerr)), terminal_agreement=float(np.mean(tagree)))
