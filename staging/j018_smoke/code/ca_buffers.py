"""Replay buffers with the sampling semantics of the official OTDF buffers (algo/utils.py ReplayBuffer /
OTReplayBuffer): one np.random.randint(0, size, size=batch) call per sample(), float32 tensors, reward and
not_done of shape (B, 1), cost of shape (B,). The data live on the GPU (identical values to the official
FloatTensor(array[ind]) copies, only faster), so for the same seed the official OTDF class sees the same batches.

MixedTargetBuffer: the target half of every batch is drawn round(B * ratio) rows from SynthER samples and the rest
from the real target data (real rows first). The CVAE of OTDF (dataset constraint) is always trained on the real
target buffer only.
"""
import numpy as np
import torch


def _t(x, device):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)


class _Data(object):
    def __init__(self, ds, device):
        n = len(ds['observations'])
        self.n = n
        self.device = device
        self.state = _t(ds['observations'], device)
        self.action = _t(ds['actions'], device)
        self.next_state = _t(ds['next_observations'], device)
        self.reward = _t(np.asarray(ds['rewards']).reshape(-1, 1), device)
        # official: not_done = 1. - terminals.reshape(-1, 1) (bool -> float64), then FloatTensor -> float32
        self.not_done = _t(1.0 - np.asarray(ds['terminals']).reshape(-1, 1).astype(np.float64), device)

    def index(self, ind):
        return torch.as_tensor(ind, dtype=torch.long, device=self.device)

    def take_t(self, i):
        return self.state[i], self.action[i], self.next_state[i], self.reward[i], self.not_done[i]

    def take(self, ind):
        return self.take_t(self.index(ind))


class TargetBuffer(object):
    def __init__(self, ds, device):
        self.data = _Data(ds, device)
        self.size = self.data.n

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return self.data.take(ind)


class SourceBuffer(object):
    def __init__(self, ds, cost, device):
        self.data = _Data(ds, device)
        self.size = self.data.n
        cost = np.asarray(cost)
        assert cost.shape == (self.size,)
        self.cost = torch.as_tensor(cost, dtype=torch.float32, device=device)   # official FloatTensor(cost[ind])

    def sample(self, batch_size):
        i = self.data.index(np.random.randint(0, self.size, size=batch_size))
        s, a, s2, r, nd = self.data.take_t(i)
        return s, a, s2, r, nd, self.cost[i]


class MixedTargetBuffer(object):
    def __init__(self, real_ds, synth_ds, ratio, device):
        assert 0.0 < ratio <= 1.0
        self.real = _Data(real_ds, device)
        self.synth = _Data(synth_ds, device)
        self.ratio = float(ratio)
        self.size = self.real.n

    def sample(self, batch_size):
        n_syn = int(round(batch_size * self.ratio))
        n_real = batch_size - n_syn
        parts = []
        if n_real > 0:
            parts.append(self.real.take(np.random.randint(0, self.real.n, size=n_real)))
        parts.append(self.synth.take(np.random.randint(0, self.synth.n, size=n_syn)))
        if len(parts) == 1:
            return parts[0]
        return tuple(torch.cat([p[k] for p in parts], 0) for k in range(5))
