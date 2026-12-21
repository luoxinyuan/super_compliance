"""Manuka35 16-site Teacher. Inference requires only PyTorch."""
from pathlib import Path

import torch
from torch import nn


def mlp(*dims):
    layers = []
    for i, (src, dst) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(src, dst))
        if i < len(dims) - 2:
            layers.extend([nn.LayerNorm(dst), nn.GELU()])
    return nn.Sequential(*layers)


class Teacher(nn.Module):
    def __init__(self, path=Path(__file__).with_name("actor_60000.pt")):
        super().__init__()
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["alpha"].item() != 1.0:
            raise ValueError("Expected a fully force-conditioned checkpoint")
        self.register_buffer("mean", state["obs_normalizer._mean"])
        self.register_buffer("std", state["obs_normalizer._std"])
        self.force_encoder = mlp(1398, 512, 512, 256, 32)
        self.decoder = mlp(1142, 2048, 1024, 512, 256, 35)
        for name in ("force_encoder", "decoder"):
            prefix = name + "."
            getattr(self, name).load_state_dict({
                k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)
            })
        self.eval()

    def forward(self, history, forces):
        if history.shape[1:] != (10, 111) or forces.shape != (len(history), 17, 16, 3):
            raise ValueError("Expected history [B,10,111] and forces [B,17,16,3]")
        h = ((history - self.mean) / (self.std + 0.01)).flatten(1)
        prompt = forces[:, [0, 1, 2, 4, 8, 16]].flatten(1) / 10.0
        z = self.force_encoder(torch.cat((h, prompt), 1)).tanh()
        return self.decoder(torch.cat((z, h), 1))


if __name__ == "__main__":
    with torch.inference_mode():
        action = Teacher()(torch.zeros(1, 10, 111), torch.zeros(1, 17, 16, 3))
        assert action.shape == (1, 35) and torch.isfinite(action).all()
        print("Manuka35 Teacher OK", tuple(action.shape))
