"""Export both variable-scale Ground16 actors with a scalar scale input."""
from pathlib import Path
import sys
import torch
import onnx

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'ground16/scale16'
sys.path.insert(0, str(RUN / 'code'))
from supermimic.models import build_mlp
from rsl_rl.modules import EmpiricalNormalization


class ScalePolicy(torch.nn.Module):
    def __init__(self, student):
        super().__init__()
        ft = RUN / 'student/ft/step_06000'
        actor = ft / 'student.pt' if student else RUN / 'teacher_60000/actor_60000.pt'
        state = torch.load(actor, map_location='cpu', weights_only=True)
        assert state['alpha'].item() == 1
        self.obs_normalizer = EmpiricalNormalization(93)
        self.force_encoder = build_mlp(1219, (512, 512, 256), 32)
        self.decoder = build_mlp(962, (2048, 1024, 512, 256), 29)
        self.load_state_dict({key: state[key] for key in self.state_dict()})
        if student:
            self.est = build_mlp(930, (512, 256), 48)
            self.est.load_state_dict(torch.load(ft / 'estimator.pt', map_location='cpu', weights_only=True))

    def forward(self, history, memory, scale, active=None):
        h = self.obs_normalizer(history).reshape(1, -1)
        if active is None:
            force = memory / 10.
        else:
            force = torch.cat((self.est(h) * active, memory[:16]))
        prompt = force[[0, 1, 2, 4, 8, 16]].reshape(1, -1)
        z = self.force_encoder(torch.cat((h, prompt, scale.reshape(1, 1)), 1)).tanh()
        action = self.decoder(torch.cat((z, h), 1))
        return action if active is None else (action, force)


if __name__ == '__main__':
    for student in (False, True):
        net = ScalePolicy(student).eval()
        inputs = {'history': torch.zeros(10, 93), 'memory' if student else 'forces': torch.zeros(17, 48),
                  'scale': torch.ones(1)}
        if student:
            inputs['active'] = torch.ones(1)
        path = ROOT / 'docs' / ('scaleStudent60.onnx' if student else 'scaleTeacher60.onnx')
        torch.onnx.export(net, tuple(inputs.values()), str(path), input_names=list(inputs),
                          output_names=['action','updated'] if student else ['action'],
                          opset_version=17, dynamo=False)
        onnx.checker.check_model(str(path))
        print(path, path.stat().st_size)
