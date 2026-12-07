"""Replicated (non-ZeRO) mixed-precision AdamW for plain data-parallel training.

Model weights (trainable ones included) stay bf16 and gradients are produced in bf16. Every rank keeps the fp32 master
copy + fp32 AdamW moments of ALL trainable tensors (identical across ranks). Per step: all-reduce (average) every grad,
clip by the global norm, step the fp32 masters, write them back to the bf16 weights. No broadcast is needed: all ranks
apply the same update to the same state. The optimizer state is therefore identical on every rank, so rank 0 alone saves
it and every rank loads that one file on resume.
"""
import torch
import torch.distributed as dist


class DDPAdamW:
    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, lr_mult=None):
        """lr_mult: optional per-tensor lr multipliers (same order as params); tensors with equal multipliers share an
        AdamW param group whose lr is (base lr) x multiplier at every step (warmup applies to all groups alike)."""
        self.params = list(params)
        self.world = dist.get_world_size()
        self.master = [p.detach().float().clone() for p in self.params]
        mult = [1.0] * len(self.params) if lr_mult is None else [float(m) for m in lr_mult]
        assert len(mult) == len(self.params)
        groups = {}
        for m, w in zip(mult, self.master):
            groups.setdefault(m, []).append(w)
        self.opt = torch.optim.AdamW([{"params": ws, "lr": lr * m, "lr_mult": m} for m, ws in groups.items()],
                                     lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fused=True)
        self.numel = sum(p.numel() for p in self.params)

    @torch.no_grad()
    def step(self, lr=None, max_norm=None):
        """Returns the global grad norm (before clipping)."""
        works = []
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            works.append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True))
        for w in works:
            w.wait()
        sq = torch.zeros((), device=self.params[0].device, dtype=torch.float32)
        for p in self.params:
            sq += p.grad.float().pow(2).sum()
        gnorm = sq.sqrt()
        scale = 1.0
        if max_norm is not None and max_norm > 0:
            scale = float((max_norm / (gnorm + 1e-6)).clamp(max=1.0))
        for m, p in zip(self.master, self.params):
            m.grad = p.grad.float().mul_(scale)
        if lr is not None:
            for g in self.opt.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)
        self.opt.step()
        for m, p in zip(self.master, self.params):
            m.grad = None
            p.copy_(m)
            p.grad = None
        return gnorm

    def state_dict(self):
        return {"opt": self.opt.state_dict(), "master": self.master, "numel": self.numel}

    def load_state_dict(self, sd):
        assert sd["numel"] == self.numel, (sd["numel"], self.numel)
        for m, s, p in zip(self.master, sd["master"], self.params):
            m.copy_(s); p.data.copy_(m)
        self.opt.load_state_dict(sd["opt"])
