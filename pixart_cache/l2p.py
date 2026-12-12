import torch

from .base import BaseCachingHelper
from .utils import make_inputs


def collect_trajectory(model, row, drawbench):
    history = []

    def hook(module, inputs, output):
        x = output[0][:, :4].flatten().to(dtype=torch.float32)
        history.append(x)

    handle = model.pipe.transformer.register_forward_hook(hook)
    try:
        model.generate(make_inputs(row, model=model, drawbench=drawbench))
    finally:
        handle.remove()

    history = torch.stack(history)
    return history


def collect_gram(model, rows, drawbench):
    n = drawbench["num_steps"]
    out = torch.zeros((n, n), dtype=torch.float64)
    for row in rows:
        traj = collect_trajectory(model, row, drawbench=drawbench)
        traj = traj.double()
        G = traj @ traj.T
        out += G.cpu()
    return out


def fit_weights(gram, full_steps, ridge=1e-6, rollout=False):
    n = len(gram)
    weights = torch.zeros_like(gram)

    basis = torch.eye(n, dtype=gram.dtype, device=gram.device)

    for t in range(1, n):
        if t in full_steps:
            continue

        H = basis[:t, :]

        A = H @ gram @ H.T
        b = H @ gram[:, t]
        reg = ridge * torch.diag(A).mean()
        
        A = A + reg * torch.eye(t, dtype=A.dtype, device=A.device)

        e = torch.zeros_like(b)
        e[-1] = 1
        b = b + reg * e
        
        w = torch.linalg.solve(A, b)
        weights[t, :t] = w

        if rollout:
            basis[t, :] = w @ H

    return weights.float()


class L2P(BaseCachingHelper):
    def __init__(self, model, weights, *, prefix_cache=None):
        super().__init__(model)
        self.weights = weights.to(device=model.device)
        self.prefix_cache = prefix_cache

    def predict(self, t):
        w = self.weights[t, :t]
        history = torch.stack([self.cached_output[i] for i in range(t)])
        history = history.to(w.dtype).flatten(1) 
        curr_step = w @ history

        return curr_step.to(self.cached_output[0].dtype).reshape_as(self.cached_output[0])

    def wrap_model(self):
        transformer = self.model.pipe.transformer
        forward = transformer.forward
        self.function_dict[transformer] = forward

        def wrapped_forward(*args, **kwargs):
            self.recalculate = self.timestep in self.compute_steps
            
            if self.recalculate and self.prefix_cache is not None:
                # Only identical full-step prefixes produce the same latent for this row.
                key = tuple(sorted(t for t in self.compute_steps if t <= self.timestep))
                if key not in self.prefix_cache:
                    self.prefix_cache[key] = forward(*args, **kwargs)[0]
                output = self.prefix_cache[key]
            elif self.recalculate:
                output = forward(*args, **kwargs)[0]
            else:
                output = self.predict(self.timestep)

            self.cached_output[self.timestep] = output
            
            if self.recalculate:
                self.last_timestep = self.timestep
            self.timestep += 1
            return (output,)

        transformer.forward = wrapped_forward
