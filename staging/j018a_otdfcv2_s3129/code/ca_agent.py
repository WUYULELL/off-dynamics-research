"""Learners of the combo-A study on the fixed official OTDF (j018). The official OTDF class
(otdf_official/algo/OTDF.py at upstream commit 92099c9, hash-checked) is imported unchanged.

Upstream commit 92099c9 (2026-11-23) made Policy.bc_loss return (B, 1), so the official update_policy computes
    exp_adv (B, 1) * bc_loss (B, 1) -> (B, 1)
and torch.mean(...) weights each row's BC loss by its own exp-advantage (advantage-weighted regression as in IQL).
The combo_a code of j013-j017 used commit 41e2e62, where bc_loss was (B,) and the product broadcast to (B, B), so the
policy cloned every row of the batch with the same weight.

  * OTDF          official class, untouched -> groups otdf_v2 (proportion 0.8), rho0_v2 (0.0), otdf_p16_v2 (0.16);
  * OTDFCoTeach   official OTDF + co-teaching (Han et al., NeurIPS 2018) on the OT-filtered source rows, the same
                  selection as combo_a: two critics (OTDF's double-Q) each pick the n_keep source rows with the
                  smallest TD error and hand them to the other critic for its Bellman regression; the value net and
                  the policy use the n_keep source rows with the smallest mean TD error of the two critics; target
                  rows are always used; n_keep = round(n_src * (1 - tau_t)), tau_t = tau * min(1, t / ramp_steps).
                  The policy loss is the fixed official form restricted to the selected rows,
                  sum(m * exp_adv * bc) / sum(m), with every factor of shape (n, 1) (asserted at every step).
make_agent checks every new agent: on a batch whose weights are built to correlate with the BC losses, the official
update_policy must equal the per-row form and differ from the old broadcast form. The check draws from its own CPU
generator, so the global random streams (and therefore the seeding of the run) are untouched.
"""
from pathlib import Path
import sys

import torch

from ca_common import CODE, OTDF_PY_SHA256, sha256_file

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


class OTDFCoTeach(OTDF):
    """Fixed official OTDF + co-teaching selection of OT-filtered source rows (see module docstring)."""

    def __init__(self, config, device, forget_rate, ramp_steps):
        super(OTDFCoTeach, self).__init__(config, device)
        assert 0.0 <= forget_rate <= 1.0 and ramp_steps >= 1
        self.forget_rate = float(forget_rate)
        self.ramp_steps = int(ramp_steps)
        self._last = None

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
    per-row mean necessarily differs from the old broadcast form mean(w) * mean(bc). Uses its own CPU generator."""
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


def make_agent(group, config, device):
    """group: dict(name, proportion, coteach=None|{forget_rate, ramp_steps}, synth=None|{ratio})."""
    assert 'fixed_awr' not in group, 'fixed_awr belongs to combo_a (41e2e62); the official code is fixed at 92099c9'
    ct = group.get('coteach')
    if ct:
        agent = OTDFCoTeach(config, device, ct['forget_rate'], ct['ramp_steps'])
    else:
        agent = OTDF(config, device)
    info = check_per_row_policy_loss(agent, device)
    print('[selfcheck] per-row policy loss confirmed for group %s: bc_loss %s, official %.6g = per-row %.6g, '
          'broadcast form %.6g' % (group['name'], tuple(info['bc_shape']), info['official'], info['per_row'],
                                   info['broadcast']), flush=True)
    return agent
