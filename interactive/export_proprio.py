"""Export Ground16 scratch A after reference removal. Only the 10x93 history is needed."""
from pathlib import Path
import sys

import torch
from rsl_rl.modules import EmpiricalNormalization
from supermimic.models import build_mlp


class ProprioMLP(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if weights['alpha'].item() != 1:
            raise ValueError('Reference removal must be complete')
        self.obs_normalizer = EmpiricalNormalization(93)
        self.interaction_encoder = build_mlp(930, (512, 512, 256), 32)
        self.decoder = build_mlp(962, (2048, 1024, 512, 256), 29)
        for name, module in self.named_children():
            prefix = name + '.'
            module.load_state_dict({k[len(prefix):]: v for k, v in weights.items()
                                    if k.startswith(prefix)}, strict=True)

    def forward(self, history):
        h = self.obs_normalizer(history).reshape(1, -1)
        z = self.interaction_encoder(h).tanh()
        return self.decoder(torch.cat((z, h), dim=1))


if __name__ == '__main__':
    out = Path(__file__).resolve().parents[1] / 'docs' / 'proprioA60.onnx'
    torch.onnx.export(ProprioMLP(sys.argv[1]).eval(), (torch.zeros(10, 93),),
                      str(out), input_names=['history'], output_names=['action'],
                      opset_version=17, dynamo=False)
