from functools import cached_property

import torch


class ThetaDecoder:
    def __init__(self, pipeline, encoded):
        self.pipeline = pipeline
        self.encoded = encoded

    def decode(self, genome):
        item = type(self.encoded)(latents=list(genome), state_dict=self.encoded.state_dict)
        return self.pipeline.decode(item, batch_size=1).state_dict

    @cached_property
    def conditioning(self):
        windows = self.pipeline.prepare_state(self.encoded.state_dict)
        positions = torch.stack([window.pos for window in windows])
        signals = {
            name: torch.stack([window.signals[name] for window in windows])
            for name in windows[0].signals
        }
        return windows, positions, signals

    def differentiable(self, genome):
        from theta.windowing import Window, to_state_dict

        model = self.pipeline.model.eval().requires_grad_(False)
        device = next(model.parameters()).device
        windows, positions, signals = self.conditioning
        config = self.pipeline.config
        # Follow the pipeline's decode path with gradients enabled.
        with torch.autocast(
            device.type, enabled=config["use_amp"], dtype=getattr(torch, config["amp_dtype"]),
        ):
            tokens = model.decode(torch.stack(genome), positions, batch_size=1, signals=signals)
        decoded = [
            Window(tokens=chunk, mask=window.mask, pos=window.pos)
            for chunk, window in zip(tokens, windows)
        ]
        return to_state_dict(decoded, self.encoded.state_dict, self.pipeline.tokenizer)
