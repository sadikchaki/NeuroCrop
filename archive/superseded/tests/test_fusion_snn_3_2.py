"""Fusion SNN tests (Obj-3): frozen image + sensor branches, one forward.

No paired training (no paired labels exist) — architecture proof only:
shapes, branch consistency with standalone nets, frozen-ness of branches.
The fusion head is randomly initialized and UNTRAINED (documented).
Run: ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_fusion_snn_3_2"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_forward_shapes():
    import torch
    from scripts.fusion_snn import FusionSNN
    net = FusionSNN()
    out = net(torch.rand(2, 3, 128, 128), torch.rand(2, 8, 9))
    assert out["disease_img"].shape == (2, 10)
    assert out["event"].shape == (2, 2)
    assert out["disease_fused"].shape == (2, 10)
    assert out["img_emb"].shape == (2, 256) and out["sen_emb"].shape == (2, 32)


def test_branches_match_standalone_nets():
    import torch
    from scripts.fusion_snn import FusionSNN
    from scripts.train_snn import SpikingCNN
    from scripts.train_sensor_snn import SensorSNN
    net = FusionSNN()
    img, win = torch.rand(2, 3, 128, 128), torch.rand(2, 8, 9)
    out = net(img, win)
    img_branch = SpikingCNN(10, img=128)
    img_branch.load_state_dict(torch.load("run_snn_tomato/best_snn.pt",
                                          map_location="cpu"))
    img_branch.eval()
    assert torch.equal(out["disease_img"].argmax(1),
                       img_branch(img, 15)[0].argmax(1))
    sen_branch = SensorSNN()
    sen_branch.load_state_dict(torch.load("run_sensor_snn_v2/best_sensor_snn.pt",
                                          map_location="cpu"))
    sen_branch.eval()
    assert torch.equal(out["event"].argmax(1), sen_branch(win)[0].argmax(1))


def test_branches_frozen_head_trainable():
    import torch
    from scripts.fusion_snn import FusionSNN
    net = FusionSNN()
    frozen = {k: v.clone() for k, v in net.img_branch.state_dict().items()}
    frozen.update({k: v.clone() for k, v in net.sen_branch.state_dict().items()})
    opt = torch.optim.SGD(net.fusion_head.parameters(), lr=0.01)
    out = net(torch.rand(2, 3, 128, 128), torch.rand(2, 8, 9))
    opt.zero_grad()
    out["disease_fused"].sum().backward()
    opt.step()
    now = dict(net.img_branch.state_dict())
    now.update(net.sen_branch.state_dict())
    assert all(torch.equal(frozen[k], v) for k, v in now.items())
