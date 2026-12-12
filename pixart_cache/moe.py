import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from .l2p import L2P


def pool(embeds, mask):
    embeds = embeds.float()
    mask = mask.unsqueeze(-1)
    return (mask * embeds).sum(dim=1) / mask.sum(dim=1)


def make_features(rows):
    features = []
    for row in rows:
        _, _, (embeds, mask) = row
        features.append(pool(embeds, mask))

    return torch.cat(features, dim=0)


def normalize_features(features, center):
    centered = features - center
    return F.normalize(centered, p=2, dim=-1)



def build_router(input_dim=4096, hidden_dim=48, num_experts=11, seed=2026):
    torch.manual_seed(seed)
    router = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, num_experts)
    )
    return router


def make_targets(mse, temperature=0.0006):
    return F.softmax(-mse.float() / temperature, dim=-1)


def train_router(router, features, mse, epochs=120, lr=0.004,
                 weight_decay=0.01, temperature=0.0006):
    center = features.mean(dim=0)
    features = normalize_features(features, center)
    targets = make_targets(mse, temperature)

    params = router.parameters()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()

        out = router(features)
        loss = F.cross_entropy(out, targets)

        loss.backward()
        optimizer.step()

        history.append(loss.item())

    return center, history

@torch.inference_mode()
def choose_experts(router, features, center):
    features = normalize_features(features, center)
    out = router(features)
    inds = out.argmax(dim=-1)
    return inds


def generate(model, inputs, router, center, bank):
    embeds = inputs['prompt_embeds']
    mask = inputs['prompt_attention_mask']
    with FlopCounterMode(display=False) as counter:
        features = pool(embeds, mask)
        j = choose_experts(router, features, center).item()
    router_flops = counter.get_total_flops()
    cache = L2P(model, bank["weights"][j])

    image, flops = model.generate(
        inputs, cache=cache, compute_steps=bank["full_steps"][j]
    )
    return image, flops + router_flops, bank["names"][j]
