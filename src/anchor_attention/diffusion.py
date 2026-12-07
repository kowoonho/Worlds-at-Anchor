import torch


class NoiseLevelSampler:
    """1000 shifted noise levels sigma' = shift sigma / (1 + (shift - 1) sigma), a uniform draw over them, and the
    noise-level-dependent loss weight w(sigma) ('bsmntw': a gaussian bump over 1000 sigma, mean 1)."""

    def __init__(self, shift, device):
        s = torch.linspace(1.0, 0.0, 1001)[:-1]
        self.sigmas = (shift * s / (1 + (shift - 1) * s)).to(device)
        t = self.sigmas * 1000
        y = torch.exp(-2 * ((t - 500) / 1000) ** 2)
        y = y - y.min()
        self.weights = y * (1000 / y.sum())

    def sample(self, b):
        i = torch.randint(0, 1000, (b,), device=self.sigmas.device)
        return self.sigmas[i], self.weights[i]


def sample_sigmas(steps, shift):
    """Inference schedule: steps + 1 shifted sigmas from 1 to 0."""
    s = torch.linspace(1.0, 0.0, steps + 1)
    return shift * s / (1 + (shift - 1) * s)


def noisy_inputs(batch, sigma, dev, cond_noise=0.0, noise=None, cond_eps=None):
    """Noisy target latents with clean reference frames. Reference perturbation: z <- (1 - a) z + a eps' on the initial
    frames (target latent 0) and on the history frames (the first frames stay clean). noise / cond_eps: fixed draws (val).
    -> (target, hist, first, x0, eps)."""
    x0 = batch["target"].to(dev, torch.bfloat16)                                # B 2 48 13 20 36
    eps = torch.randn_like(x0, dtype=torch.float32) if noise is None else noise
    s = sigma.view(-1, 1, 1, 1, 1, 1).float()
    xt = (1 - s) * x0.float() + s * eps
    init = x0[:, :, :, :1].float()
    hist = batch["hist"].to(dev).float()
    if cond_noise > 0:
        e0, eh = cond_eps if cond_eps is not None else (torch.randn_like(init), torch.randn_like(hist))
        init = (1 - cond_noise) * init + cond_noise * e0
        hist = (1 - cond_noise) * hist + cond_noise * eh
    xt[:, :, :, :1] = init
    return xt.to(torch.bfloat16), hist.to(torch.bfloat16), batch["first"].to(dev, torch.bfloat16), x0.float(), eps


def flow_loss(pred, x0, eps):
    """L_flow before the w(sigma) weighting (Eq. 9): per-sample, per-agent MSE between the predicted velocity and
    eps - z on the target latents 1..12 -> [B, 2]."""
    return ((pred - (eps - x0)) ** 2)[:, :, :, 1:].mean(dim=(2, 3, 4, 5))


def depth_loss(depth_preds, log_depth_gt):
    """L_depth (Eq. 10): mean over the R refinement stages of mean |u^(r) - log rho*| over the unobserved anchors
    (depth_preds: the per-stage log-depth predictions, model.forward) -> (loss, per-stage errors [R] detached)."""
    err = torch.stack([(p - log_depth_gt).abs().mean() for p in depth_preds])
    return err.mean(), err.detach()
