from contextlib import contextmanager
from operator import index

from .config import NUM_STEPS


class BaseCachingHelper:
    def __init__(self, model):
        self.model = model
        self.num_steps = getattr(model, "num_steps", NUM_STEPS)
        self.function_dict = {}
        self.set_default()

    def set_default(self):
        self.timestep = 0
        self.last_timestep = None
        self.recalculate = True
        self.compute_steps = set()
        self.cached_output = {}

    @contextmanager
    def inference(self, compute_steps=None):
        steps = range(self.num_steps) if compute_steps is None else compute_steps
        steps = set(map(index, steps))
        if 0 not in steps or not steps.issubset(range(self.num_steps)):
            raise ValueError(f"Include step 0 and use indices in [0, {self.num_steps - 1}].")
        self.compute_steps = steps
        try:
            self.wrap_model()
            yield
        finally:
            for module, forward in self.function_dict.items():
                module.forward = forward
            self.function_dict.clear()
            self.set_default()

    def wrap_transformer(self):
        transformer = self.model.pipe.transformer
        forward = transformer.forward
        self.function_dict[transformer] = forward

        def wrapped_forward(*args, **kwargs):
            self.recalculate = self.timestep in self.compute_steps
            output = forward(*args, **kwargs)
            if self.recalculate:
                self.last_timestep = self.timestep
            self.timestep += 1
            return output

        transformer.forward = wrapped_forward

    def wrap_model(self):
        raise NotImplementedError
