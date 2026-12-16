"""Learners of j018b on the fixed official OTDF (otdf_official/algo/OTDF.py at upstream commit 92099c9, hash-checked
and imported unchanged; Policy.bc_loss returns (B, 1), so the official policy loss weights each row by its own
exp-advantage).

  * OTDFDiag       official OTDF, train() untouched, plus read-only policy diagnostics
                   -> otdf_v2 (proportion 0.8), rho0_v2 (0.0), otdf_p16_v2 (0.16)
  * OTDFValueOnly  "OTDF-VQ": official train() untouched; source rows train Q and V only. update_policy hands the
                   last n_tar = 128 rows (the official train() concatenates source first, target last) of the
                   advantage / state / action batch to the official per-row update_policy, so the BC term and the
                   CVAE regulariser use the target rows only, the loss is a mean over 128 rows, and the advantage is
                   the one the official train() computed before the V step -> otdf_vq_v2
  * OTDFCoTeach    the co-teaching learner of j018a (unchanged training computation) plus the same diagnostics
                   -> otdf_c_v2

Diagnostics (read only, no random numbers, no training tensor touched): over the `window` training steps that end at
each evaluation point (t with (t - 1) % every >= every - window), sums of the actor's advantage weights
w = min(exp(beta * A), 100), weighted BC losses, advantages, BC losses and clamp counts, split into source rows used
by the actor, target rows, and source rows of the critic batch that the actor does not use. diag_flush() turns them
into statistics (ca_common.finalize_diag) at the evaluation point. Weight and loss shares are not gradient shares.

make_agent checks every new agent (all checks use their own generator or a forked random state, so the random
streams of the run are untouched): the official policy loss is per row (as in j018a); for OTDF-VQ additionally, on a
102 + 128-row batch, replacing the source rows leaves the actor loss and its gradient unchanged (CVAE term off and on)
and both equal the official update on the 128 target rows alone.
"""
from pathlib import Path
import sys

import torch

from ca_common import CODE, DIAG_KEYS, OTDF_PY_SHA256, finalize_diag, sha256_file

_OFFICIAL = CODE / 'otdf_official'
assert sha256_file(_OFFICIAL / 'algo' / 'OTDF.py') == OTDF_PY_SHA256, \
    'otdf_official/algo/OTDF.py is not the official file of upstream commit 92099c9'
if str(_OFFICIAL) not in sys.path:
    sys.path.insert(0, str(_OFFICIAL))
import algo.OTDF as _otdf_module  # noqa: E402
assert Path(_otdf_module.__file__).resolve() == (_OFFICIAL / 'algo' / 'OTDF.py').resolve(), 'wrong algo.OTDF imported'
from algo.OTDF import OTDF  # noqa: E402


def _rank(x):
    """Rank (0 = smallest) of each entry of a 1-D tensor, using sorts only (deterministic on CUDA)."""
    order = torch.sort(x, stable=True)[1]
    return torch.sort(order, stable=True)[1]


class _PolicyDiag(object):
    """Read-only statistics of the actor's advantage-weighted BC term (see module docstring)."""

    def _diag_setup(self, diag):
        self._acc = None
        self._diag_every = self._diag_window = None
        if diag:
            every, window = int(diag['every']), int(diag['window'])
            assert 1 <= window <= every, 'diagnostic window must lie inside one evaluation interval'
            self._diag_every, self._diag_window = every, window
            self._acc = dict((k, torch.zeros((), device=self.device)) for k in DIAG_KEYS)

    def _diag_on(self):
        return (self._acc is not None and self.total_it >= 1
                and (self.total_it - 1) % self._diag_every >= self._diag_every - self._diag_window)

    def _diag_add(self, adv, w, bc, a_src, a_tar, u_src, critic_rows):
        """adv, w, bc and the 0/1 masks are (n, 1) tensors; a_src / a_tar: rows of the actor's BC term,
        u_src: source rows of the critic batch that the actor does not use (or None)."""
        with torch.no_grad():
            n = adv.shape[0]
            assert adv.shape == w.shape == bc.shape == a_src.shape == a_tar.shape == (n, 1), \
                (adv.shape, w.shape, bc.shape, a_src.shape, a_tar.shape)
            acc = self._acc
            acc['steps'] += 1.0
            acc['critic_rows'] += float(critic_rows)
            clamp = (w >= 100.0).float()
            for name, m in (('src', a_src), ('tar', a_tar)):
                acc[name + '_rows'] += m.sum()
                acc[name + '_w'] += (w * m).sum()
                acc[name + '_wbc'] += (w * bc * m).sum()
                acc[name + '_adv'] += (adv * m).sum()
                acc[name + '_bc'] += (bc * m).sum()
                acc[name + '_clamp'] += (clamp * m).sum()
            used = a_src + a_tar
            acc['w_share_step'] += (w * a_src).sum() / (w * used).sum().clamp(min=1e-12)
            acc['wbc_share_step'] += (w * bc * a_src).sum() / (w * bc * used).sum().clamp(min=1e-12)
            if u_src is not None:
                assert u_src.shape == (n, 1), u_src.shape
                acc['unused_rows'] += u_src.sum()
                acc['unused_w'] += (w * u_src).sum()
                acc['unused_adv'] += (adv * u_src).sum()
                acc['unused_clamp'] += (clamp * u_src).sum()

    def diag_flush(self):
        """Statistics of the window that ended at this evaluation point; resets the sums. None without diagnostics."""
        if self._acc is None:
            return None
        sums = dict((k, float(v)) for k, v in self._acc.items())
        for v in self._acc.values():
            v.zero_()
        return finalize_diag(sums, self.total_it)

    def _diag_official_batch(self, adv, state, action, actor_uses_source):
        """Diagnostics for the official batch layout: first n - n_tar rows source, last n_tar rows target."""
        with torch.no_grad():
            n = state.shape[0]
            n_src = n - self.n_tar
            assert n_src >= 0, (n, self.n_tar)
            adv = adv.detach()
            w = torch.exp(self.temp * adv).clamp(max=100.0)
            bc = self.policy.bc_loss(state, action)
            src = torch.zeros(n, 1, device=adv.device)
            src[:n_src] = 1.0
            tar = 1.0 - src
            if actor_uses_source:
                self._diag_add(adv, w, bc, src, tar, None, n)
            else:
                self._diag_add(adv, w, bc, torch.zeros_like(src), tar, src, n)


class OTDFDiag(_PolicyDiag, OTDF):
    """Official OTDF (train() untouched) with read-only policy diagnostics."""

    def __init__(self, config, device, diag=None):
        OTDF.__init__(self, config, device)
        self.n_tar = int(config['batch_size'])
        self._diag_setup(diag)

    def update_policy(self, advantage_batch, state_batch, action_batch):
        if self._diag_on():
            self._diag_official_batch(advantage_batch, state_batch, action_batch, actor_uses_source=True)
        return OTDF.update_policy(self, advantage_batch, state_batch, action_batch)


class OTDFValueOnly(OTDFDiag):
    """OTDF-VQ: source rows train Q and V only; the official per-row actor update sees the 128 target rows."""

    def __init__(self, config, device, diag=None):
        OTDFDiag.__init__(self, config, device, diag)
        self.n_src_expected = int(self.n_tar * float(config['proportion']))

    def update_policy(self, advantage_batch, state_batch, action_batch):
        n = state_batch.shape[0]
        assert advantage_batch.shape[0] == n and action_batch.shape[0] == n
        if self.total_it >= 1:
            assert n == self.n_src_expected + self.n_tar, \
                'critic batch has %d rows, expected %d source + %d target' % (n, self.n_src_expected, self.n_tar)
        if self._diag_on():
            self._diag_official_batch(advantage_batch, state_batch, action_batch, actor_uses_source=False)
        k = self.n_tar
        return OTDF.update_policy(self, advantage_batch[-k:], state_batch[-k:], action_batch[-k:])


class OTDFCoTeach(_PolicyDiag, OTDF):
    """Fixed official OTDF + co-teaching selection of OT-filtered source rows (training as in j018a) + diagnostics.

    Two critics each pick the n_keep source rows with the smallest TD error and hand them to the other critic for its
    Bellman regression; the value net and the policy use the n_keep source rows with the smallest mean TD error;
    target rows are always used; n_keep = round(n_src * (1 - tau_t)), tau_t = tau * min(1, t / ramp_steps). The policy
    loss is the fixed official form restricted to the selected rows, sum(m * exp_adv * bc) / sum(m)."""

    def __init__(self, config, device, forget_rate, ramp_steps, diag=None):
        OTDF.__init__(self, config, device)
        assert 0.0 <= forget_rate <= 1.0 and ramp_steps >= 1
        self.forget_rate = float(forget_rate)
        self.ramp_steps = int(ramp_steps)
        self._last = None
        self.n_tar = int(config['batch_size'])
        self._diag_setup(diag)

    def current_forget_rate(self):
        return self.forget_rate * min(1.0, self.total_it / float(self.ramp_steps))

    def train(self, src_replay_buffer, tar_replay_buffer, batch_size=128, writer=None):
        self.total_it += 1
        dev = self.device

        src_state, src_action, src_next_state, src_reward, src_not_done, src_cost = src_replay_buffer.sample(batch_size)
        tar_state, tar_action, tar_next_state, tar_reward, tar_not_done = tar_replay_buffer.sample(batch_size)

        # ---- OTDF source filtering, unchanged (batch-normalised OT score, keep the top `proportion`)
        src_cost = (src_cost - torch.max(src_cost)) / (torch.max(src_cost) - torch.min(src_cost))
        src_filter_num = int(batch_size * self.config['proportion'])
        filter_cost, indices = torch.topk(src_cost, src_filter_num)       # sorted: position = OT rank
        src_state = src_state[indices]
        src_action = src_action[indices]
        src_next_state = src_next_state[indices]
        src_reward = src_reward[indices]
        src_not_done = src_not_done[indices]
        src_cost = src_cost[indices]

        state = torch.cat([src_state, tar_state], 0)
        action = torch.cat([src_action, tar_action], 0)
        next_state = torch.cat([src_next_state, tar_next_state], 0)
        reward = torch.cat([src_reward, tar_reward], 0)
        not_done = torch.cat([src_not_done, tar_not_done], 0)
        n_src, n = src_state.shape[0], state.shape[0]
        n_tar = n - n_src

        weight = torch.ones(n, device=dev)
        if self.config['weight']:
            weight[:n_src] = torch.exp(src_cost)
        weight = weight.unsqueeze(1)
        self.weight = weight

        # ---- co-teaching selection (no gradients; current V for the Bellman target)
        tau_t = self.current_forget_rate()
        n_keep = int(round(n_src * (1.0 - tau_t)))
        ones_tar = torch.ones(n_tar, device=dev)
        with torch.no_grad():
            y0 = reward + not_done * self.discount * self.v_func(next_state)
            q1, q2 = self.q_funcs(state, action)
            e1 = ((q1 - y0) ** 2).squeeze(1)
            e2 = ((q2 - y0) ** 2).squeeze(1)
            r1, r2 = _rank(e1[:n_src]), _rank(e2[:n_src])
            ravg = _rank((e1[:n_src] + e2[:n_src]) * 0.5)
            small1 = (r1 < n_keep).float()          # small loss under critic 1 -> trains critic 2
            small2 = (r2 < n_keep).float()          # small loss under critic 2 -> trains critic 1
            small_avg = (ravg < n_keep).float()     # value net and policy
            m_q1 = torch.cat([small2, ones_tar]).unsqueeze(1)
            m_q2 = torch.cat([small1, ones_tar]).unsqueeze(1)
            m_pi = torch.cat([small_avg, ones_tar]).unsqueeze(1)
            self._last = dict(tau=tau_t, n_src=n_src, n_keep=n_keep, overlap=(small1 * small2).sum(),
                              in_ot_top=small_avg[:n_keep].sum() if n_keep > 0 else torch.zeros((), device=dev),
                              td_src=((e1[:n_src] + e2[:n_src]) * 0.5).mean(), td_tar=((e1[n_src:] + e2[n_src:]) * 0.5).mean(),
                              td_kept=(((e1[:n_src] + e2[:n_src]) * 0.5) * small_avg).sum() / small_avg.sum().clamp(min=1.0))

        # ---- value net (expectile regression) on the selected rows; official order: V before Q
        with torch.no_grad():
            q_t1, q_t2 = self.target_q_funcs(state, action)
            q_t = torch.min(q_t1, q_t2)
        v = self.v_func(state)
        adv = q_t - v
        assert adv.shape == m_pi.shape == (n, 1), (adv.shape, m_pi.shape)
        v_loss = (torch.abs(self.lam - (adv < 0).float()) * adv ** 2 * m_pi).sum() / m_pi.sum()
        self.v_optimizer.zero_grad()
        v_loss.backward()
        self.v_optimizer.step()

        # ---- critics: cross-update on the peer's small-loss rows (value target from the updated V, as official)
        with torch.no_grad():
            value_target = reward + not_done * self.discount * self.v_func(next_state)
        q_1, q_2 = self.q_funcs(state, action)
        assert q_1.shape == value_target.shape == weight.shape == m_q1.shape == (n, 1), \
            (q_1.shape, value_target.shape, weight.shape, m_q1.shape)
        q_loss = (weight * m_q1 * (q_1 - value_target) ** 2).sum() / m_q1.sum() \
            + (weight * m_q2 * (q_2 - value_target) ** 2).sum() / m_q2.sum()
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()
        self.update_target()

        # ---- policy on the selected rows: fixed official form, each row weighted by its own exp-advantage
        for p in self.q_funcs.parameters():
            p.requires_grad = False
        exp_adv = torch.exp(self.temp * adv.detach()).clamp(max=100.0)            # (n, 1)
        bc = self.policy.bc_loss(state, action)                                    # (n, 1) at commit 92099c9
        assert exp_adv.shape == bc.shape == (n, 1), (exp_adv.shape, bc.shape)
        cnt = m_pi.sum()
        pi_loss = (exp_adv * bc * m_pi).sum() / cnt
        if self._diag_on():
            src_rows = torch.zeros(n, 1, device=dev)
            src_rows[:n_src] = 1.0
            self._diag_add(adv.detach(), exp_adv, bc.detach(), src_rows * m_pi, (1.0 - src_rows) * m_pi,
                           src_rows * (1.0 - m_pi), n)
        if not self.config['noreg']:
            pi, _, _ = self.policy(state)
            log_beta = self.vae_policy.dataset_prob(state, pi, beta=0.4, num_samples=10)   # (n,)
            assert log_beta.shape == (n,), log_beta.shape
            pi_loss = pi_loss - self.config['reg_weight'] * (log_beta.unsqueeze(1) * m_pi).sum() / cnt
        self.policy_optimizer.zero_grad()
        pi_loss.backward()
        self.policy_optimizer.step()
        self.policy_lr_schedule.step()
        for p in self.q_funcs.parameters():
            p.requires_grad = True

    def ct_stats(self):
        """Co-teaching statistics of the last training step (called at evaluation points only)."""
        if self._last is None:
            return None
        d = self._last
        nk = max(int(d['n_keep']), 1)
        return dict(step=int(self.total_it), forget_rate=float(d['tau']), n_src=int(d['n_src']), n_keep=int(d['n_keep']),
                    critic_overlap=float(d['overlap']) / nk, kept_in_ot_top=float(d['in_ot_top']) / nk,
                    td_src_mean=float(d['td_src']), td_tar_mean=float(d['td_tar']), td_kept_mean=float(d['td_kept']))


def check_per_row_policy_loss(agent, device, batch=16):
    """Fails unless the official policy loss weights each row by its own exp-advantage (upstream fix 92099c9).

    The advantages are built from the standardised BC losses, so the weights correlate with the BC losses and the
    per-row mean necessarily differs from the old broadcast form mean(w) * mean(bc). Uses its own CPU generator.
    For OTDF-VQ the 16-row batch is shorter than 128 rows, so the slice keeps all of it."""
    gen = torch.Generator().manual_seed(20261214)
    sdim, adim = int(agent.config['state_dim']), int(agent.config['action_dim'])
    s = torch.randn(batch, sdim, generator=gen).to(device)
    a = (torch.rand(batch, adim, generator=gen) * 1.8 - 0.9).to(device)
    saved = agent.config['noreg']
    agent.config['noreg'] = True                    # the CVAE term does not depend on the weights; it samples noise
    try:
        with torch.no_grad():
            bc = agent.policy.bc_loss(s, a)
            assert tuple(bc.shape) == (batch, 1), 'bc_loss has shape %s, expected (%d, 1)' % (tuple(bc.shape), batch)
            z = (bc - bc.mean()) / (bc.std() + 1e-8)
            adv = z * (0.5 / max(float(agent.temp), 1e-3))
            official = agent.update_policy(adv, s, a)
    finally:
        agent.config['noreg'] = saved
    w = torch.exp(agent.temp * adv).clamp(max=100.0)
    per_row = (w * bc).mean()
    broadcast = w.mean() * bc.mean()
    assert official.dim() == 0, 'policy loss is not a scalar'
    assert torch.allclose(official, per_row, rtol=1e-4, atol=1e-7), \
        'official policy loss %.8g differs from the per-row form %.8g' % (float(official), float(per_row))
    assert float(per_row) - float(broadcast) > 1e-4 * abs(float(per_row)), \
        'per-row form %.8g does not exceed the broadcast form %.8g' % (float(per_row), float(broadcast))
    return dict(bc_shape=list(bc.shape), official=float(official), per_row=float(per_row), broadcast=float(broadcast))


def _close(x, y, rtol, atol):
    if x is None or y is None:
        return x is None and y is None
    return bool(torch.allclose(x, y, rtol=rtol, atol=atol))


def check_target_only_actor(agent, device):
    """OTDF-VQ: on a (102 + 128)-row batch the actor loss and its gradient do not change when only the source rows are
    replaced, and they equal the official update_policy on the 128 target rows alone; CVAE term off and on. Random
    numbers: its own CPU generator for the inputs, and a forked RNG (restored afterwards) reseeded before each call so
    that the CVAE term draws the same noise. Gradients come from torch.autograd.grad, so no .grad field is touched."""
    n_tar, n_src = agent.n_tar, agent.n_src_expected
    gen = torch.Generator().manual_seed(20261215)
    sdim, adim = int(agent.config['state_dim']), int(agent.config['action_dim'])
    scale = 0.5 / max(float(agent.temp), 1e-3)

    def rows(k):
        s = torch.randn(k, sdim, generator=gen)
        a = torch.rand(k, adim, generator=gen) * 1.8 - 0.9
        adv = torch.randn(k, 1, generator=gen) * scale
        return s.to(device), a.to(device), adv.to(device)

    s_t, a_t, adv_t = rows(n_tar)
    s_1, a_1, adv_1 = rows(n_src)
    s_2, a_2, adv_2 = rows(n_src)
    adv_2 = adv_2 * 5.0 + 1.0 / max(float(agent.temp), 1e-3)       # large source advantages: would dominate if used
    params = [p for p in agent.policy.parameters() if p.requires_grad]
    devices = list(range(torch.cuda.device_count())) if str(device).startswith('cuda') else []
    saved = agent.config['noreg']
    out = {}
    try:
        for noreg in (True, False):
            agent.config['noreg'] = noreg
            with torch.random.fork_rng(devices=devices):
                got = []
                for s_s, a_s, adv_s in ((s_1, a_1, adv_1), (s_2, a_2, adv_2)):
                    torch.manual_seed(97)
                    loss = agent.update_policy(torch.cat([adv_s, adv_t]), torch.cat([s_s, s_t]), torch.cat([a_s, a_t]))
                    got.append((loss.detach(), torch.autograd.grad(loss, params, allow_unused=True)))
                torch.manual_seed(97)
                ref = OTDF.update_policy(agent, adv_t, s_t, a_t)
                ref_grads = torch.autograd.grad(ref, params, allow_unused=True)
            (l1, g1), (l2, g2) = got
            ref = ref.detach()
            tag = 'noreg' if noreg else 'reg'
            assert bool(torch.isfinite(l1)) and bool(torch.isfinite(l2)) and bool(torch.isfinite(ref)), (tag, l1, l2, ref)
            assert _close(l1, l2, 1e-6, 1e-8), '%s: actor loss changed with the source rows (%.10g vs %.10g)' % (tag, l1, l2)
            assert _close(l1, ref, 1e-6, 1e-8), '%s: actor loss %.10g differs from the target-only official %.10g' % (tag, l1, ref)
            for x, y, z in zip(g1, g2, ref_grads):
                assert _close(x, y, 1e-5, 1e-8), '%s: actor gradient changed with the source rows' % tag
                assert _close(x, z, 1e-5, 1e-8), '%s: actor gradient differs from the target-only official one' % tag
            out[tag] = dict(loss=float(l1), loss_other_source=float(l2), official_target_only=float(ref))
    finally:
        agent.config['noreg'] = saved
    return out


def make_agent(group, config, device, diag=None):
    """group: dict(name, proportion, coteach=None|{forget_rate, ramp_steps}, actor='all'|'target_only',
    synth=None|{ratio}); diag: None or dict(every, window) for the read-only policy diagnostics."""
    assert 'fixed_awr' not in group, 'fixed_awr belongs to combo_a (41e2e62); the official code is fixed at 92099c9'
    ct = group.get('coteach')
    actor = group.get('actor', 'all')
    assert actor in ('all', 'target_only'), actor
    if ct:
        assert actor == 'all', 'co-teaching and the target-only actor are not combined in j018b'
        agent = OTDFCoTeach(config, device, ct['forget_rate'], ct['ramp_steps'], diag=diag)
    elif actor == 'target_only':
        agent = OTDFValueOnly(config, device, diag=diag)
    else:
        agent = OTDFDiag(config, device, diag=diag)
    info = check_per_row_policy_loss(agent, device)
    print('[selfcheck] per-row policy loss confirmed for group %s: bc_loss %s, official %.6g = per-row %.6g, '
          'broadcast form %.6g' % (group['name'], tuple(info['bc_shape']), info['official'], info['per_row'],
                                   info['broadcast']), flush=True)
    if actor == 'target_only':
        vq = check_target_only_actor(agent, device)
        print('[selfcheck] target-only actor confirmed for group %s: %s' % (group['name'], vq), flush=True)
    return agent
