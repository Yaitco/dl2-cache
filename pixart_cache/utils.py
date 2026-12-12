import torch


def make_inputs(row, model, drawbench):
    _, seed, (embeds, mask) = row
    empty, empty_mask = drawbench["empty"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return dict(
        prompt_embeds=embeds,
        prompt_attention_mask=mask,
        negative_prompt_embeds=empty,
        negative_prompt_attention_mask=empty_mask,
        latents=torch.randn(model.latent_shape, generator=rng, dtype=embeds.dtype, device="cpu"),
    )
