import numpy as np
from tqdm.auto import tqdm

import torch
from torch import nn

from .config import NUM_STEPS
from .l2p import L2P, fit_weights
from .utils import make_inputs


class BudgetPolicy(nn.Module):
    def __init__(self, num_steps=NUM_STEPS, initial_steps=None):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, num_steps - 1)
        )

        if initial_steps is not None:
            with torch.no_grad():
                self.net[-1].bias.zero_()
                for t in initial_steps[1:]:
                    self.net[-1].bias[t - 1] = 2.5


    def forward(self):
        x = self.net[0].weight.new_ones(1)
        return self.net(x)


def log_probability(logits, ranking, k=9):
    ranked = logits[ranking]
    logp = torch.logcumsumexp(ranked.flip(-1), dim=-1).flip(-1)
    logp = ranked - logp
    log_probs = logp[..., :k-1].sum(dim=-1)
    return log_probs


def sample_schedules(logits, k=9, num_samples=6):
    noise = logits.new_empty(num_samples, len(logits)).exponential_()
    noise = -torch.log(noise)

    noised_logits = logits + noise
    inds = torch.argsort(noised_logits, dim=-1, descending=True)

    log_probs = log_probability(logits, inds, k=k)

    topk = inds[:, :k - 1].sort().values + 1
    schedules = torch.cat((topk.new_zeros((num_samples, 1)), topk), dim=-1)

    return schedules, log_probs


def get_schedule(logits, k=9):
    inds = torch.topk(logits, k=k-1).indices.sort().values + 1
    inds = torch.nn.functional.pad(inds, (1, 0))
    return inds.tolist()

@torch.inference_mode()
def score(model, row, drawbench, gram, full_steps, ridge=1e-6, *, prefix_cache=None):
    weights = fit_weights(gram, full_steps, ridge, rollout=True)
    l2p = L2P(model, weights, prefix_cache=prefix_cache)

    _, seed, _ = row
    reference, _ = drawbench["references"][seed]
    inputs = make_inputs(row, model=model, drawbench=drawbench)
    image, _ = model.generate(inputs, cache=l2p, compute_steps=full_steps)

    diff = np.subtract(image, reference.numpy(), dtype=np.float32)
    error = np.mean((diff / 255) ** 2)

    return float(error)


def policy_loss(log_probs, errors, entropy_coef=0.01):
    errors = torch.as_tensor(errors, device=log_probs.device, dtype=log_probs.dtype)

    losses = 1000 * errors + entropy_coef * log_probs.detach()

    n = len(losses)
    mean_loss = losses.mean()
    advantages = (n / (n - 1)) * (losses - mean_loss)

    return (advantages * log_probs).mean()


def train_policy(
    policy, model, rows, drawbench, gram, k=9, num_samples=6,
    lr=0.008, entropy_coef=0.01,
):
    params = policy.parameters()
    optimizer = torch.optim.Adam(params, lr=lr)

    history = []
    mse_cache = {}
    for row in tqdm(rows):
        logits = policy()
        schedules, log_probs = sample_schedules(logits, k, num_samples)
        prefix_cache = {}
        scores = []
        for steps in schedules.tolist():
            key = (row[0], row[1], tuple(steps))
            if key not in mse_cache:
                mse_cache[key] = score(model, row, drawbench, gram, steps, prefix_cache=prefix_cache)
            scores.append(mse_cache[key])
        loss = policy_loss(log_probs, scores, entropy_coef)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=5.0)
        optimizer.step()

        history.append({
            "loss": loss.item(),
            "mean_mse": np.mean(scores),
            "min_mse": min(scores),
        })

    schedule = get_schedule(policy(), k)
    return schedule, history
