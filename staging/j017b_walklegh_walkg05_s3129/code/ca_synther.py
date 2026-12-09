"""SynthER (Lu, Ball, Teh, Parker-Holder, NeurIPS 2023; github.com/conglu1997/SynthER, MIT licence) in plain PyTorch.

Ported from synther/diffusion/{denoiser_network,elucidated_diffusion,norm,utils}.py at commit e6835a5 without the
gin / accelerate / einops / ema_pytorch / wandb dependencies (the server environment has none of them).
Settings = config/resmlp_w1024_denoiser.gin (which includes resmlp_denoiser.gin):
  inputs [s, a, r, s', terminal]; standard normaliser, terminal dimension not normalised; residual MLP denoiser
  (dim_t 128, width 1024, 6 blocks, random Fourier time features of dim 16, ReLU, no layer norm);
  elucidated diffusion (EDM) with sigma_data 1, P_mean -1.2, P_std 1.2, sigma in [0.002, 80], rho 7,
  stochastic Heun sampler with 128 steps, S_churn 80, S_tmin 0.05, S_tmax 50, S_noise 1.003, no clamping;
  AdamW lr 3e-4, betas (0.9, 0.99), weight decay 0, cosine schedule, gradient-norm clip 1.0, 100k steps,
  batch 256 (SynthER's small_batch_size for datasets below 800k rows), EMA beta 0.995 updated every 10 steps
  (ema_pytorch warm-up: copy for the first 100 steps, decay 1 - (1 + t)^(-2/3) capped at beta);
  terminals thresholded at 0.5 after sampling.
Deviation (documented): sampled actions are clipped to [-1, 1] (the policy is tanh-squashed).
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- denoiser network

class RandomOrLearnedSinusoidalPosEmb(nn.Module):
    def __init__(self, dim, is_random=False):
        super(RandomOrLearnedSinusoidalPosEmb, self).__init__()
        assert dim % 2 == 0
        self.weights = nn.Parameter(torch.randn(dim // 2), requires_grad=not is_random)

    def forward(self, x):
        x = x[:, None]
        freqs = x * self.weights[None, :] * 2 * math.pi
        return torch.cat((x, freqs.sin(), freqs.cos()), dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, dim_in, dim_out, activation='relu', layer_norm=True):
        super(ResidualBlock, self).__init__()
        self.linear = nn.Linear(dim_in, dim_out, bias=True)
        self.ln = nn.LayerNorm(dim_in) if layer_norm else nn.Identity()
        self.activation = getattr(F, activation)

    def forward(self, x):
        return x + self.linear(self.activation(self.ln(x)))


class ResidualMLP(nn.Module):
    def __init__(self, input_dim, width, depth, output_dim, activation='relu', layer_norm=False):
        super(ResidualMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, width),
            *[ResidualBlock(width, width, activation, layer_norm) for _ in range(depth)],
            nn.LayerNorm(width) if layer_norm else nn.Identity(),
        )
        self.activation = getattr(F, activation)
        self.final_linear = nn.Linear(width, output_dim)

    def forward(self, x):
        return self.final_linear(self.activation(self.network(x)))


class ResidualMLPDenoiser(nn.Module):
    def __init__(self, d_in, dim_t=128, mlp_width=1024, num_layers=6, learned_sinusoidal_dim=16,
                 random_fourier_features=True, activation='relu', layer_norm=False):
        super(ResidualMLPDenoiser, self).__init__()
        self.residual_mlp = ResidualMLP(dim_t, mlp_width, num_layers, d_in, activation, layer_norm)
        self.proj = nn.Linear(d_in, dim_t)
        self.time_mlp = nn.Sequential(
            RandomOrLearnedSinusoidalPosEmb(learned_sinusoidal_dim, random_fourier_features),
            nn.Linear(learned_sinusoidal_dim + 1, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t),
        )

    def forward(self, x, timesteps):
        return self.residual_mlp(self.proj(x) + self.time_mlp(timesteps))


# ----------------------------------------------------------------------------- normaliser

class Normalizer(nn.Module):
    """SynthER 'standard' normaliser: (x - mean) / (std + eps); skipped dimensions keep mean 0, std 1."""

    def __init__(self, data, skip_dims=(), eps=1e-5):
        super(Normalizer, self).__init__()
        mean = data.mean(dim=0)
        std = data.std(dim=0) + eps
        for d in skip_dims:
            mean[d] = 0.0
            std[d] = 1.0
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def unnormalize(self, x):
        return x * self.std + self.mean


# ----------------------------------------------------------------------------- elucidated diffusion

class ElucidatedDiffusion(nn.Module):
    def __init__(self, net, normalizer, event_dim, num_sample_steps=128, sigma_min=0.002, sigma_max=80.,
                 sigma_data=1.0, rho=7., P_mean=-1.2, P_std=1.2, S_churn=80., S_tmin=0.05, S_tmax=50., S_noise=1.003):
        super(ElucidatedDiffusion, self).__init__()
        self.net = net
        self.normalizer = normalizer
        self.event_dim = int(event_dim)
        self.num_sample_steps = num_sample_steps
        self.sigma_min, self.sigma_max, self.sigma_data, self.rho = sigma_min, sigma_max, sigma_data, rho
        self.P_mean, self.P_std = P_mean, P_std
        self.S_churn, self.S_tmin, self.S_tmax, self.S_noise = S_churn, S_tmin, S_tmax, S_noise

    @property
    def device(self):
        return next(self.net.parameters()).device

    def c_skip(self, sigma):
        return (self.sigma_data ** 2) / (sigma ** 2 + self.sigma_data ** 2)

    def c_out(self, sigma):
        return sigma * self.sigma_data * (self.sigma_data ** 2 + sigma ** 2) ** -0.5

    def c_in(self, sigma):
        return 1 * (sigma ** 2 + self.sigma_data ** 2) ** -0.5

    def c_noise(self, sigma):
        return torch.log(sigma.clamp(min=1e-20)) * 0.25

    def preconditioned_network_forward(self, noised_inputs, sigma):
        batch = noised_inputs.shape[0]
        if isinstance(sigma, float):
            sigma = torch.full((batch,), sigma, device=noised_inputs.device)
        padded = sigma.view(batch, 1)
        net_out = self.net(self.c_in(padded) * noised_inputs, self.c_noise(sigma))
        return self.c_skip(padded) * noised_inputs + self.c_out(padded) * net_out

    def sample_schedule(self, num_sample_steps):
        n = num_sample_steps
        inv_rho = 1 / self.rho
        steps = torch.arange(n, device=self.device, dtype=torch.float32)
        sigmas = (self.sigma_max ** inv_rho + steps / (n - 1) * (self.sigma_min ** inv_rho - self.sigma_max ** inv_rho)) ** self.rho
        return F.pad(sigmas, (0, 1), value=0.)

    def score_fn(self, x, sigma):
        return (x - self.preconditioned_network_forward(x, sigma)) / sigma

    @torch.no_grad()
    def sample(self, batch_size, num_sample_steps=None):
        """Stochastic Heun sampler (EDM Algorithm 2), no clamping; returns unnormalised samples."""
        n = num_sample_steps or self.num_sample_steps
        shape = (batch_size, self.event_dim)
        sigmas = self.sample_schedule(n)
        g = min(self.S_churn / n, math.sqrt(2) - 1)
        gammas = torch.where((sigmas >= self.S_tmin) & (sigmas <= self.S_tmax),
                             torch.full_like(sigmas, g), torch.zeros_like(sigmas))
        x = sigmas[0] * torch.randn(shape, device=self.device)
        for i in range(n):
            sigma, sigma_next, gamma = float(sigmas[i].item()), float(sigmas[i + 1].item()), float(gammas[i].item())
            eps = self.S_noise * torch.randn(shape, device=self.device)
            sigma_hat = sigma + gamma * sigma
            x_hat = x + math.sqrt(sigma_hat ** 2 - sigma ** 2) * eps
            d = self.score_fn(x_hat, sigma_hat)
            x_next = x_hat + (sigma_next - sigma_hat) * d
            if sigma_next != 0:
                d_prime = self.score_fn(x_next, sigma_next)
                x_next = x_hat + 0.5 * (sigma_next - sigma_hat) * (d + d_prime)
            x = x_next
        return self.normalizer.unnormalize(x)

    def loss_weight(self, sigma):
        return (sigma ** 2 + self.sigma_data ** 2) * (sigma * self.sigma_data) ** -2

    def forward(self, inputs):
        inputs = self.normalizer.normalize(inputs)
        b = inputs.shape[0]
        sigmas = (self.P_mean + self.P_std * torch.randn((b,), device=inputs.device)).exp()
        noised = inputs + sigmas.view(b, 1) * torch.randn_like(inputs)
        denoised = self.preconditioned_network_forward(noised, sigmas)
        losses = F.mse_loss(denoised, inputs, reduction='none').mean(dim=1)
        return (losses * self.loss_weight(sigmas)).mean()


# ----------------------------------------------------------------------------- EMA (ema_pytorch semantics)

class EMA(object):
    def __init__(self, model, beta=0.995, update_after_step=100, update_every=10, inv_gamma=1.0, power=2. / 3., min_value=0.0):
        self.online = model
        self.ema_model = copy.deepcopy(model)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.beta, self.update_after_step, self.update_every = beta, update_after_step, update_every
        self.inv_gamma, self.power, self.min_value = inv_gamma, power, min_value
        self.step = 0
        self.initted = False

    def _copy(self):
        for e, p in zip(self.ema_model.parameters(), self.online.parameters()):
            e.data.copy_(p.data)
        for e, b in zip(self.ema_model.buffers(), self.online.buffers()):
            e.data.copy_(b.data)

    def current_decay(self):
        epoch = max(self.step - self.update_after_step - 1, 0)
        if epoch <= 0:
            return 0.0
        value = 1 - (1 + epoch / self.inv_gamma) ** -self.power
        return min(max(value, self.min_value), self.beta)

    @torch.no_grad()
    def update(self):
        step = self.step
        self.step += 1
        if step % self.update_every != 0:
            return
        if step <= self.update_after_step:
            self._copy()
            return
        if not self.initted:
            self._copy()
            self.initted = True
        decay = self.current_decay()
        for e, p in zip(self.ema_model.parameters(), self.online.parameters()):
            e.data.lerp_(p.data, 1.0 - decay)
        for e, b in zip(self.ema_model.buffers(), self.online.buffers()):
            e.data.copy_(b.data)


# ----------------------------------------------------------------------------- train / sample

def build_model(x, width=1024, depth=6):
    d = x.shape[1]
    net = ResidualMLPDenoiser(d_in=d, dim_t=128, mlp_width=width, num_layers=depth, learned_sinusoidal_dim=16,
                              random_fourier_features=True, activation='relu', layer_norm=False)
    return ElucidatedDiffusion(net, Normalizer(x, skip_dims=(d - 1,)), event_dim=d).to(x.device)


def train(x_np, device, steps=100000, batch=256, lr=3e-4, width=1024, depth=6, log_every=1000, progress=None):
    """Trains on rows of x_np = [s, a, r, s', terminal]; returns (model, ema, loss log)."""
    x = torch.as_tensor(np.ascontiguousarray(x_np), dtype=torch.float32, device=device)
    model = build_model(x, width, depth)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ema = EMA(model, beta=0.995, update_every=10)
    n = x.shape[0]
    order, pos = None, n
    log, run_sum, run_cnt = [], 0.0, 0
    for step in range(1, steps + 1):
        if pos >= n:                                   # new epoch (shuffle, last batch may be short)
            order = torch.as_tensor(np.random.permutation(n), dtype=torch.long, device=device)
            pos = 0
        xb = x[order[pos:pos + batch]]
        pos += batch
        loss = model(xb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update()
        sched.step()
        run_sum += float(loss.item()) if step % 50 == 0 or step == steps else 0.0
        run_cnt += 1 if step % 50 == 0 or step == steps else 0
        if step % log_every == 0 or step == steps:
            if not math.isfinite(run_sum):
                raise FloatingPointError('non-finite diffusion loss at step %d' % step)
            log.append([step, run_sum / max(run_cnt, 1)])
            run_sum, run_cnt = 0.0, 0
            if progress is not None:
                progress(step)
    return model, ema, log


@torch.no_grad()
def sample(ema_model, num_samples, sample_steps=128, sample_batch=100000):
    ema_model.eval()
    out, left = [], int(num_samples)
    while left > 0:
        b = min(sample_batch, left)
        out.append(ema_model.sample(b, sample_steps).float().cpu().numpy())
        left -= b
    x = np.concatenate(out, 0)
    if not np.isfinite(x).all():
        raise FloatingPointError('non-finite diffusion samples')
    return x


def split(x, state_dim, action_dim, terminal_threshold=0.5):
    """[s, a, r, s', d] -> dict like a D4RL dataset (SynthER split_diffusion_samples + action clipping)."""
    s, a = state_dim, action_dim
    raw_actions = x[:, s:s + a]
    ds = dict(observations=x[:, :s].astype(np.float32),
              actions=np.clip(raw_actions, -1.0, 1.0).astype(np.float32),
              rewards=x[:, s + a].astype(np.float32),
              next_observations=x[:, s + a + 1:s + a + 1 + s].astype(np.float32),
              terminals=(x[:, -1] > terminal_threshold))
    clip_frac = float(np.mean(np.abs(raw_actions) > 1.0))
    return ds, clip_frac


def inputs_of(ds):
    return np.hstack([ds['observations'], ds['actions'], np.asarray(ds['rewards']).reshape(-1, 1),
                      ds['next_observations'], np.asarray(ds['terminals']).reshape(-1, 1).astype(np.float32)]).astype(np.float32)


@torch.no_grad()
def nearest_distances(a, b, exclude_self=False, chunk=1024):
    """Euclidean distance from each row of a to its nearest row of b (torch tensors on one device)."""
    out = []
    for i in range(0, a.shape[0], chunk):
        d = torch.cdist(a[i:i + chunk], b)
        if exclude_self:   # a and b are the same set: mask the diagonal with an elementwise comparison
            rows = torch.arange(i, min(i + chunk, a.shape[0]), device=a.device)
            cols = torch.arange(b.shape[0], device=a.device)
            d = d + (rows[:, None] == cols[None, :]).float() * 1e9
        out.append(d.min(dim=1)[0])
    return torch.cat(out).cpu().numpy()
