"""Export just the force-conditioned action path of a 10-, 12- or 16-site Teacher."""
from pathlib import Path
import sys
import torch
from rsl_rl.modules import EmpiricalNormalization
from supermimic.models import MultiEncoderAE, build_mlp
from supermimic.force import observe

ROOT = Path(__file__).resolve().parents[1]


class Teacher(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        weights = torch.load(path, map_location='cpu', weights_only=True)
        assert weights['alpha'].item() == 1.
        self.obs_normalizer = EmpiricalNormalization(93)
        width = weights['force_encoder.0.weight'].shape[1]
        assert width in (1110, 1146, 1218)
        self.force_dim = (width - 930) // 6
        self.force_encoder = build_mlp(width, (512, 512, 256), 32)
        self.decoder = build_mlp(962, (2048, 1024, 512, 256), 29)
        self.load_state_dict({k: weights[k] for k in self.state_dict()})

    def forward(self, history, forces):
        prompt = observe(forces.unsqueeze(0))
        return MultiEncoderAE.from_force(self, history.unsqueeze(0), prompt)


if __name__ == '__main__':
    checkpoint = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'logs/proprio10_1217/320k/actor.pt'
    teacher = Teacher(checkpoint).eval()
    if teacher.force_dim != 30 and len(sys.argv) < 3:
        sys.exit("Specify an output path for the ground policy")
    output = Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'docs/teacher320.onnx'
    torch.onnx.export(teacher, (torch.zeros(10,93), torch.zeros(17,teacher.force_dim)),
                      str(output), input_names=['history','forces'],
                      output_names=['action'], opset_version=17, dynamo=False)
