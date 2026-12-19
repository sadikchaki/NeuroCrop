"""Obj-3 fusion SNN (architecture proof): frozen trained branches, one forward.

Image branch = PlantVillage tomato SpikingCNN (run_snn_tomato, frozen);
sensor branch = multi-event sensor SNN (run_sensor_snn_v2, frozen).
Embeddings tapped via forward hooks (no changes to train files):
mean lif3 spikes [B,256] + mean lif2 spikes [B,32] -> fusion head -> 10.
The fusion head is randomly initialized and UNTRAINED: no paired
image+sensor labels exist anywhere. Training it honestly needs field
collection (paired leaf photo + sensor window + outcome). Until then this
proves wiring/consistency, not performance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = Path(__file__).resolve().parent.parent

from train_snn import SpikingCNN  # noqa: E402
from train_sensor_snn import SensorSNN  # noqa: E402


class FusionSNN(torch.nn.Module):
    def __init__(self, timesteps: int = 15):
        super().__init__()
        self.timesteps = timesteps
        self.img_branch = SpikingCNN(10, img=128)
        self.img_branch.load_state_dict(
            torch.load(BASE / "run_snn_tomato/best_snn.pt", map_location="cpu"))
        self.sen_branch = SensorSNN()
        self.sen_branch.load_state_dict(
            torch.load(BASE / "run_sensor_snn_v2/best_sensor_snn.pt",
                       map_location="cpu"))
        for branch in (self.img_branch, self.sen_branch):
            branch.eval()
            for p in branch.parameters():
                p.requires_grad_(False)
        self.fusion_head = torch.nn.Linear(256 + 32, 10)  # UNTRAINED
        self._img_hits: list = []
        self._sen_hits: list = []
        self.img_branch.lif3.register_forward_hook(
            lambda _m, _i, o: self._img_hits.append(o[0].detach()))
        self.sen_branch.lif2.register_forward_hook(
            lambda _m, _i, o: self._sen_hits.append(o[0].detach()))

    def forward(self, img, win):
        self._img_hits.clear()
        self._sen_hits.clear()
        d_img, _, _ = self.img_branch(img, self.timesteps)
        event, _ = self.sen_branch(win)
        img_emb = torch.stack(self._img_hits).mean(0)
        sen_emb = torch.stack(self._sen_hits).mean(0)
        return {"disease_img": d_img, "event": event,
                "img_emb": img_emb, "sen_emb": sen_emb,
                "disease_fused": self.fusion_head(
                    torch.cat([img_emb, sen_emb], dim=1))}
