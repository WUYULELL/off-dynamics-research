"""Learners of the combo-A study. The official OTDF class (otdf_official/algo/OTDF.py, hash-checked) is imported
unchanged; the variants are subclasses.

Finding that shapes the design (official OTDF, commit 41e2e62): update_policy computes
    exp_adv  (B, 1)  *  policy.bc_loss(...)  (B,)   ->  broadcast to (B, B)
so torch.mean(...) equals mean(exp_adv) * mean(bc_loss): every row of the batch is cloned with the same weight
and the critic only rescales the BC term. (ODRL's IQL keeps bc_loss as (B, action_dim), so its weights are per
row.) Consequences used below:
  * OTDF            official class, untouched (bug included) -> the baseline of the paper's code;
  * OTDFFixedAWR    same, but each row's BC loss is weighted by its own exp-advantage (the IQL policy extraction
                    the OTDF paper describes) -> diagnostic group only;
  * OTDFCoTeach     official OTDF + co-teaching (Han et al., NeurIPS 2018) on the OT-filtered source rows:
                    two critics (OTDF's double-Q) each pick the n_keep source rows with the smallest TD error and
                    hand them to the other critic for its Bellman regression; the value net and the policy use
                    the n_keep source rows with the smallest mean TD error of the two critics. Target rows are
                    always used. n_keep = round(n_src * (1 - tau_t)), tau_t = tau * min(1, t / ramp_steps)
                    (Co-teaching's linear warm-up of the forget rate). The policy loss keeps the official form
                    (mean over selected rows of exp_adv times mean of BC) unless fixed_awr is set, so the only
                    change to OTDF is which source rows are used. With tau = 0 it computes OTDF's losses.
"""
from pathlib import Path
import sys

import torch

from ca_common import CODE, OTDF_PY_SHA256, sha256_file

_OFFICIAL = CODE / 'otdf_official'
assert sha256_file(_OFFICIAL / 'algo' / 'OTDF.py') == OTDF_PY_SHA256, 'otdf_official/algo/OTDF.py is not the official file'
if str(_OFFICIAL) not in sys.path:
    sys.path.insert(0, str(_OFFICIAL))
import algo.OTDF as _otdf_module  # noqa: E402
assert Path(_otdf_module.__file__).resolve() == (_OFFICIAL / 'algo' / 'OTDF.py').resolve(), 'wrong algo.OTDF imported'
from algo.OTDF import OTDF  # noqa: E402


def _rank(x):
    """Rank (0 = smallest) of each entry of a 1-D tensor, using sorts only (deterministic on CUDA)."""
    order = torch.sort(x, stable=True)[1]
    return torch.sort(order, stable=True)[1]


class OTDFFixedAWR(OTDF):
    """Official OTDF with per-row advantage weights in the policy loss (diagnostic group)."""

    def update_policy(self, advantage_batch, state_batch, action_batch):
        exp_adv = torch.exp(self.temp * advantage_batch.detach()).clamp(max=100.0).squeeze(1)   # (B,)
        bc_loss = self.policy.bc_loss(state_batch, action_batch)                                # (B,)
        policy_loss = torch.mean(exp_adv * bc_loss)
        if not self.config['noreg']:
            pi, _, _ = self.policy(state_batch)
            log_beta = self.vae_policy.dataset_prob(state_batch, pi, beta=0.4, num_samples=10)
            policy_loss -= self.config['reg_weight'] * log_beta.mean()
        return policy_loss


class OTDFCoTeach(OTDF):
    """Official OTDF + co-teaching selection of OT-filtered source rows (see module docstring)."""

    def __init__(self, config, device, forget_rate, ramp_steps, fixed_awr=False):
        super(OTDFCoTeach, self).__init__(config, device)
        assert 0.0 <= forget_rate <= 1.0 and ramp_steps >= 1
        self.forget_rate = float(forget_rate)
        self.ramp_steps = int(ramp_steps)
        self.fixed_awr = bool(fixed_awr)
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
        v_loss = (torch.abs(self.lam - (adv < 0).float()) * adv ** 2 * m_pi).sum() / m_pi.sum()
        self.v_optimizer.zero_grad()
        v_loss.backward()
        self.v_optimizer.step()

        # ---- critics: cross-update on the peer's small-loss rows (value target from the updated V, as official)
        with torch.no_grad():
            value_target = reward + not_done * self.discount * self.v_func(next_state)
        q_1, q_2 = self.q_funcs(state, action)
        q_loss = (weight * m_q1 * (q_1 - value_target) ** 2).sum() / m_q1.sum() \
            + (weight * m_q2 * (q_2 - value_target) ** 2).sum() / m_q2.sum()
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()
        self.update_target()

        # ---- policy on the selected rows
        for p in self.q_funcs.parameters():
            p.requires_grad = False
        exp_adv = torch.exp(self.temp * adv.detach()).clamp(max=100.0)            # (n, 1)
        bc = self.policy.bc_loss(state, action).unsqueeze(1)                       # (n, 1)
        cnt = m_pi.sum()
        if self.fixed_awr:
            pi_loss = (exp_adv * bc * m_pi).sum() / cnt
        else:   # official form: mean(exp_adv) * mean(bc), here over the selected rows
            pi_loss = ((exp_adv * m_pi).sum() / cnt) * ((bc * m_pi).sum() / cnt)
        if not self.config['noreg']:
            pi, _, _ = self.policy(state)
            log_beta = self.vae_policy.dataset_prob(state, pi, beta=0.4, num_samples=10).unsqueeze(1)
            pi_loss = pi_loss - self.config['reg_weight'] * (log_beta * m_pi).sum() / cnt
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


def make_agent(group, config, device):
    """group: dict(name, proportion, coteach=None|{forget_rate, ramp_steps}, fixed_awr=bool, synth=None|{ratio})."""
    ct = group.get('coteach')
    if ct:
        return OTDFCoTeach(config, device, ct['forget_rate'], ct['ramp_steps'], fixed_awr=bool(group.get('fixed_awr')))
    if group.get('fixed_awr'):
        return OTDFFixedAWR(config, device)
    return OTDF(config, device)
