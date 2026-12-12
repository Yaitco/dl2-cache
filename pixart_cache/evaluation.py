import base64
import csv
import zlib
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from .config import TFLOP_BUDGET
from .utils import make_inputs


HEADER = ("id", "pixels")


def write_image(writer, prompt_id, image):
    for strip_id, strip in enumerate(np.split(np.asarray(image), 64)):
        compressed = zlib.compress(strip.tobytes(), level=1)
        encoded = base64.b64encode(compressed).decode("ascii")
        writer.writerow((f"p{prompt_id:03d}-s{strip_id:02d}", encoded))


def evaluate_drawbench(
    dataset, cache=None, compute_steps=None, output_path="submission.csv", *, model, drawbench,
    generate=None,
):
    prompt_ids = {(prompt, seed): i for i, (prompt, seed, _) in enumerate(drawbench["rows"])}
    if compute_steps is not None:
        compute_steps = tuple(compute_steps)

    errors = []
    total_flops = 0
    path = Path(output_path)

    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)

        for row in tqdm(dataset):
            prompt, seed, _ = row
            prompt_id = prompt_ids[prompt, seed]
            reference, _ = drawbench["references"][seed]
            inputs = make_inputs(row, model=model, drawbench=drawbench)
            if generate is None:
                image, flops = model.generate(inputs, cache=cache, compute_steps=compute_steps)
            else:
                image, flops, _ = generate(model, inputs)

            diff = np.subtract(image, reference.numpy(), dtype=np.float32)
            errors.append(np.mean((diff / 255) ** 2))
            total_flops += flops
            write_image(writer, prompt_id, image)

    mean_tflops = total_flops / len(errors) / 1e12
    print(f"Mean pixel MSE: {np.mean(errors):.6f}")
    print(f"Mean denoising cost: {mean_tflops:.2f} TFLOPs per image")

    if mean_tflops > TFLOP_BUDGET:
        path.unlink()
        raise ValueError(f"Mean cost exceeds the budget of {TFLOP_BUDGET} TFLOPs per image.")

    return path
