from .base import BaseCachingHelper


class FORA(BaseCachingHelper):
    def wrap_layer(self, layer):
        forward = layer.forward
        self.function_dict[layer] = forward

        def wrapped_forward(*args, **kwargs):
            if self.recalculate:
                self.cached_output[layer] = forward(*args, **kwargs)
            return self.cached_output[layer]

        layer.forward = wrapped_forward

    def wrap_model(self):
        self.wrap_transformer()
        for block in self.model.pipe.transformer.transformer_blocks:
            for layer in (block.attn1, block.attn2, block.ff):
                self.wrap_layer(layer)
