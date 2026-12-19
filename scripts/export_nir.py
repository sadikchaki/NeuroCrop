"""Obj-5 (neuromorphic readiness): export the deployed sensor SNN to NIR.

NIR (Neuromorphic Intermediate Representation, Pedersen et al., Nature
Communications 2024) is the common format that neuromorphic chips and
simulators load (e.g. Loihi 2 via Lava, SpiNNaker2, Xylo/Rockpool, Norse).
Graph: input(8) -> Affine -> LIF(64) -> Affine -> LIF(32) -> Affine -> output(2);
LIF parameters use snntorch's own mapping (dt = 1e-4, tau = dt/(1-beta),
r = tau/dt, threshold 1, reset by subtraction). The class is the sum of the
output over the 7 time steps (metadata).

Check: the WRITTEN file is read back and simulated by an independent numpy
interpreter of the NIR nodes; its outputs are compared with the PyTorch model
on the simulated held-out week. This shows the file is complete and correct; it
is not a run on neuromorphic hardware.

Run: python scripts/export_nir.py --out runs/run_nir_export
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nir
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from early_warning import WINDOW  # noqa: E402
from train_sensor_snn import load_sensor_model, load_series  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
DT = 1e-4


def to_nir(net) -> nir.NIRGraph:
    def lif(layer, n):
        beta = np.full(n, float(layer.beta))
        tau = DT / (1 - beta)
        return nir.LIF(tau=tau, r=tau / DT, v_leak=np.zeros(n), v_threshold=np.full(n, float(layer.threshold)),
                       v_reset=np.zeros(n))

    aff = lambda l: nir.Affine(weight=l.weight.detach().numpy().astype(np.float64),  # noqa: E731
                               bias=l.bias.detach().numpy().astype(np.float64))
    nodes = {"input": nir.Input(input_type=np.array([net.fc1.in_features])),
             "fc1": aff(net.fc1), "lif1": lif(net.lif1, net.fc1.out_features),
             "fc2": aff(net.fc2), "lif2": lif(net.lif2, net.fc2.out_features),
             "readout": aff(net.readout), "output": nir.Output(output_type=np.array([net.readout.out_features]))}
    edges = [("input", "fc1"), ("fc1", "lif1"), ("lif1", "fc2"), ("fc2", "lif2"), ("lif2", "readout"), ("readout", "output")]
    return nir.NIRGraph(nodes=nodes, edges=edges, metadata={
        "name": "NeuroCrop sensor SNN (send-on-delta early warning)", "dt": DT, "timesteps": WINDOW - 1,
        "trained_reset": "snntorch subtract (delayed one step); NIR LIF semantics: reset to v_reset=0", "decision": "sum output over timesteps; argmax; class 1 = stress",
        "input_coding": "send-on-delta ON/OFF spikes for air_temp, RH, soil VWC, CO2 (spike_encode.sod_encode)"})


def simulate(g: nir.NIRGraph, x: np.ndarray, reset: str) -> np.ndarray:
    """Independent numpy interpreter of this chain. x: [B, T, n_in].
    reset="snntorch": threshold subtracted one step after the spike (how the model was trained);
    reset="nir": membrane set to v_reset right after a spike (NIR LIF definition, what a NIR platform does)."""
    order, cur = [], "input"
    nxt = dict(g.edges)
    while cur in nxt:
        cur = nxt[cur]
        order.append(cur)
    mem = {k: 0.0 for k in order if isinstance(g.nodes[k], nir.LIF)}
    spk = {k: 0.0 for k in mem}
    total = 0.0
    for t in range(x.shape[1]):
        h = x[:, t]
        for k in order:
            n = g.nodes[k]
            if isinstance(n, nir.Affine):
                h = h @ n.weight.T + n.bias
            elif isinstance(n, nir.LIF):
                beta = 1 - DT / n.tau
                v = beta * mem[k] + (DT / n.tau) * n.r * h
                if reset == "snntorch":
                    v = v - spk[k] * n.v_threshold
                s = (v > n.v_threshold).astype(float)
                mem[k] = np.where(s > 0, n.v_reset, v) if reset == "nir" else v
                spk[k] = s
                h = s
        total = total + h
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=BASE / "runs/run_sensor_snn_sod")
    ap.add_argument("--csv", type=Path, default=BASE / "data/sim/earlywarn_holdout.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net, encode = load_sensor_model(a.run)
    g = to_nir(net)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "sensor_snn.nir"
    nir.write(path, g)
    g2 = nir.read(path)

    _, _, raw = load_series(a.csv)
    W = np.stack([raw[i:i + WINDOW] for i in range(len(raw) - WINDOW + 1)])
    x = encode(W)
    with torch.no_grad():
        ref = net(torch.from_numpy(x))[0].numpy()
    exact = simulate(g2, x.astype(np.float64), "snntorch")
    nirsem = simulate(g2, x.astype(np.float64), "nir")
    res = {"file": path.as_posix(), "bytes": path.stat().st_size, "nodes": list(g2.nodes), "windows": len(x),
           "file_check_snntorch_semantics": {"max_abs_logit_diff": float(np.abs(exact - ref).max()),
                                             "same_decision": float((exact.argmax(1) == ref.argmax(1)).mean())},
           "nir_reset_semantics": {"same_decision": float((nirsem.argmax(1) == ref.argmax(1)).mean()),
                                   "stress_windows_pytorch": int(ref.argmax(1).sum()),
                                   "stress_windows_nir": int(nirsem.argmax(1).sum())},
           "nir_version": nir.version,
           "note": "file read back and simulated by an independent numpy interpreter; NOT run on neuromorphic hardware"}
    (a.out / "nir_export.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    assert res["file_check_snntorch_semantics"]["max_abs_logit_diff"] < 1e-3, "exported numbers do not reproduce the model"


if __name__ == "__main__":
    main()
