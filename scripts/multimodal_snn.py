"""Obj-3: one spiking network that reads a leaf photo AND the zone's sensors.

Architecture (all spiking, T = 15 steps):
  image branch   frozen spiking image network: either the GAP spiking CNN
                 (256 hidden spikes per step) or the converted spiking ResNet-18
                 (--converted: 512 last-layer spike rates over its own T steps,
                 re-encoded as Bernoulli spikes over the fusion's 15 steps)
  sensor branch  4 sensor levels (2 h mean: air temp, RH, soil moisture, CO2)
                 -> population coding: 8 Gaussian receptive-field neurons per
                 sensor = 32 input spikes per step
  fusion         [256 + 32] -> LIF 64 -> LIF 10 (membrane readout)
Controls trained identically: image-only head (sensor input removed) and
sensor-only head.

DATA HONESTY: no real paired photo+sensor+label data exists yet. Training and
testing pair each image with a SIMULATED sensor window drawn from published
favourable-weather ranges for its class (PROFILES below; approximate, from
extension literature) with probability P_INF, otherwise from generic weather.
This tests whether the architecture CAN use sensor evidence; it does not
answer RQ2 (whether real sensors help) because the correlation is injected.
Controls: shuffled sensors and uninformative sensors must fall back to
image-only accuracy, otherwise the gain is an artefact.

Run:
  python scripts/multimodal_snn.py features --converted runs/run_field_rn18_tom/snn_converted_p999_T128.pt   (WSL: needs `datasets`)
  python scripts/multimodal_snn.py features --weights runs/run_field_gap_tom/best_snn.pt         (alternative image branch)
  python scripts/multimodal_snn.py train --out runs/run_multimodal_snn
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spike_encode import BOUNDS, SENSOR_KEYS  # noqa: E402
from tomato_labels import PV_TOMATO_10  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
CACHE = BASE / "data/cache/img_spikes.npz"
STEPS, N_POP, P_INF = 15, 8, 0.6

# Favourable conditions (air temp degC, RH %) per class. Approximate ranges
# from extension sources: Clemson HGIC tomato diseases (late blight cool/wet),
# Rutgers + Virginia Tech SPES-820 (leaf mold RH>85 %, 18-27 degC), UMass
# tomato leaf blights (blights/Septoria need leaf wetness), U. Delaware + UMD
# two-spotted spider mite (hot, dry). Viruses: vector/mechanical spread, weak
# weather link -> generic. Soil moisture and CO2: generic for every class.
GENERIC = {"t": (15.0, 35.0), "rh": (30.0, 95.0)}
PROFILES = {
    "Tomato___Late_blight": {"t": (15.0, 24.0), "rh": (90.0, 100.0)},
    "Tomato___Leaf_Mold": {"t": (18.0, 27.0), "rh": (85.0, 100.0)},
    "Tomato___Early_blight": {"t": (24.0, 30.0), "rh": (80.0, 95.0)},
    "Tomato___Septoria_leaf_spot": {"t": (20.0, 25.0), "rh": (85.0, 100.0)},
    "Tomato___Bacterial_spot": {"t": (24.0, 30.0), "rh": (85.0, 100.0)},
    "Tomato___Target_Spot": {"t": (20.0, 28.0), "rh": (85.0, 100.0)},
    "Tomato___Spider_mites Two-spotted_spider_mite": {"t": (27.0, 35.0), "rh": (25.0, 50.0)},
}


def sample_sensors(labels: np.ndarray, rng: np.random.Generator, p_inf: float = P_INF) -> np.ndarray:
    """[N] class ids -> [N, 4] simulated 2-h mean readings (SIMULATED)."""
    out = np.empty((len(labels), len(SENSOR_KEYS)))
    for i, c in enumerate(labels):
        prof = PROFILES.get(PV_TOMATO_10[c]) if rng.random() < p_inf else None
        prof = prof or GENERIC
        out[i, 0] = rng.uniform(*prof["t"])
        out[i, 1] = min(100.0, rng.uniform(*prof["rh"]))
        out[i, 2] = rng.uniform(10.0, 45.0)    # soil moisture: uninformative
        out[i, 3] = rng.normal(420.0, 15.0)    # CO2: uninformative
    return out


def population_code(values: np.ndarray, rng: np.random.Generator, steps: int = STEPS) -> np.ndarray:
    """[N, 4] readings -> [N, steps, 4*N_POP] Bernoulli spikes from Gaussian receptive fields."""
    lo, hi = np.array([b[0] for b in BOUNDS]), np.array([b[1] for b in BOUNDS])
    z = (np.clip(values, lo, hi) - lo) / (hi - lo)                       # [N, 4] in 0..1
    centres = np.linspace(0, 1, N_POP)
    sigma = 1.0 / (N_POP - 1)
    p = np.exp(-((z[..., None] - centres) ** 2) / (2 * sigma ** 2)).reshape(len(values), -1)
    return (rng.random((len(values), steps, p.shape[1])) < p[:, None, :]).astype(np.float32)


class FusionSNN(torch.nn.Module):
    def __init__(self, n_img: int = 256, n_sen: int = 4 * N_POP, mode: str = "fusion", beta: float = 0.9):
        import snntorch as snn
        super().__init__()
        self.mode = mode
        n_in = {"fusion": n_img + n_sen, "image": n_img, "sensor": n_sen}[mode]
        self.fc1 = torch.nn.Linear(n_in, 64)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=snn.surrogate.fast_sigmoid())
        self.fc2 = torch.nn.Linear(64, 10)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=snn.surrogate.fast_sigmoid(), reset_mechanism="none")

    def forward(self, img_spk, sen_spk):
        """img_spk [B, T, 256], sen_spk [B, T, 32] -> logits [B, 10]."""
        x = {"fusion": lambda: torch.cat([img_spk, sen_spk], -1), "image": lambda: img_spk,
             "sensor": lambda: sen_spk}[self.mode]()
        self.lif1.reset_mem()
        self.lif2.reset_mem()
        out = 0
        for t in range(x.shape[1]):
            s1, _ = self.lif1(self.fc1(x[:, t]))
            s2, m2 = self.lif2(self.fc2(s1))
            out = out + s2 + m2
        return out


# ---------------- image spikes (frozen backbone) ----------------
def image_spikes(net, items, device) -> tuple[np.ndarray, np.ndarray]:
    from torchvision import transforms as T
    tf = T.Compose([T.Resize((128, 128)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats, ys = [], []
    with torch.no_grad():
        for i in range(0, len(items), 64):
            batch = items[i:i + 64]
            x = torch.stack([tf(load()) for load, _ in batch]).to(device)
            for attr in ("lif1", "lif2", "lif3"):
                getattr(net, attr).reset_mem()
            steps = []
            for _ in range(STEPS):
                s1, _ = net.lif1(net.conv1(x))
                s2, _ = net.lif2(net.conv2(net.pool(s1)))
                s3, _ = net.lif3(net.fc1(net.gapool(net.pool(s2)).flatten(1)))
                steps.append(s3.cpu().numpy().astype(np.uint8))
            feats.append(np.stack(steps, 1))
            ys += [y for _, y in batch]
    return np.concatenate(feats), np.array(ys)


def converted_rates(snn, items, device, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean input to the converted network's final fc over T steps (= spike rates
    of the last spiking layer after average pooling)."""
    from torchvision import transforms as Tr
    tf = Tr.Compose([Tr.Resize((224, 224)), Tr.ToTensor(), Tr.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    grab = []
    h = snn.fc.register_forward_pre_hook(lambda m, inp: grab.append(inp[0].detach()))
    feats, ys = [], []
    with torch.no_grad():
        for i in range(0, len(items), 32):
            batch = items[i:i + 32]
            x = torch.stack([tf(load()) for load, _ in batch]).to(device)
            for m in snn.modules():
                if hasattr(m, "reset"):
                    m.reset()
            grab.clear()
            for _ in range(T):
                snn(x)
            feats.append(torch.stack(grab).mean(0).cpu().numpy())
            ys += [y for _, y in batch]
    h.remove()
    return np.concatenate(feats), np.array(ys)


def cmd_features(a) -> None:
    from field_data import plantdoc, plantvillage, tom2024
    from train_snn import SpikingCNN
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.converted:
        snn = torch.load(a.converted, map_location="cpu", weights_only=False).to(device).eval()
    else:
        net = SpikingCNN(10, img=128, gap=True)
        net.load_state_dict(torch.load(a.weights, map_location="cpu"))
        net.to(device).eval()
    sets = {"pv_train": plantvillage("train", n=a.pv_train, seed=7), "pv_val": plantvillage("val", n=a.pv_val, seed=7),
            "pv_test": plantvillage("test", n=a.pv_test, seed=7), "pd_train": plantdoc("train"), "pd_val": plantdoc("val"),
            "pd_test": plantdoc("test"), "tom_train": tom2024("train"), "tom_val": tom2024("val"),
            "tom_test": tom2024("test")}
    arrays = {}
    for name, items in sets.items():
        if not items:
            continue
        if a.converted:
            X, y = converted_rates(snn, items, device, a.timesteps)
        else:
            X, y = image_spikes(net, items, device)
        arrays[f"{name}_X"], arrays[f"{name}_y"] = X, y
        print(f"{name}: {X.shape} spike rate {X.mean():.3f}", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    if a.converted:  # rates -> 15-step Bernoulli spikes, scaled by the train-set max per feature
        scale = np.maximum(np.concatenate([v for k, v in arrays.items() if k.endswith("train_X")]).max(0), 1e-6)
        rng = np.random.default_rng(0)
        for k in [k for k in arrays if k.endswith("_X")]:
            p = np.clip(arrays[k] / scale, 0, 1)
            arrays[k] = (rng.random((len(p), STEPS, p.shape[1])) < p[:, None, :]).astype(np.uint8)
    np.savez_compressed(CACHE, weights=str(a.converted or a.weights), **arrays)


def cmd_train(a) -> None:
    d = np.load(CACHE)
    names = sorted({k[:-2] for k in d.files if k.endswith("_X")})
    get = lambda pre, part: [n for n in names if n.endswith(part) and n.startswith(pre)]
    split = lambda part: (np.concatenate([d[f"{n}_X"] for n in get("", part)]),
                          np.concatenate([d[f"{n}_y"] for n in get("", part)]))
    Xtr, ytr = split("_train")
    Xva, yva = split("_val")
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    Str = population_code(sample_sensors(ytr, rng), rng)
    Sva = population_code(sample_sensors(yva, rng), rng)
    t = lambda z: torch.from_numpy(np.asarray(z, dtype=np.float32))
    results = {"data": "image spikes real; sensor windows SIMULATED from class weather profiles",
               "p_informative": P_INF, "backbone": str(d["weights"]), "models": {}}
    models = {}
    for mode in ("fusion", "image", "sensor"):
        net = FusionSNN(n_img=Xtr.shape[-1], mode=mode)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        ce = torch.nn.CrossEntropyLoss()
        best, best_state = -1.0, None
        for ep in range(a.epochs):
            net.train()
            perm = torch.randperm(len(ytr))
            for b in perm.split(128):
                opt.zero_grad()
                ce(net(t(Xtr[b]), t(Str[b])), torch.from_numpy(ytr[b])).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                acc = float((net(t(Xva), t(Sva)).argmax(1).numpy() == yva).mean())
            if acc > best:
                best, best_state = acc, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        net.eval()
        models[mode] = net
        results["models"][mode] = {"val_acc": best, "params": sum(p.numel() for p in net.parameters())}
        print(f"{mode}: val acc {best:.3f}", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({m: n.state_dict() for m, n in models.items()}, a.out / "multimodal_snn.pt")
    test_rng = np.random.default_rng(a.seed + 1000)
    tests = {}
    for n in get("", "_test"):
        X, y = d[f"{n}_X"], d[f"{n}_y"]
        S = population_code(sample_sensors(y, test_rng), test_rng)
        S_shuf = S[test_rng.permutation(len(y))]
        S_none = population_code(sample_sensors(y, test_rng, p_inf=0.0), test_rng)
        with torch.no_grad():
            acc = lambda m, s: float((models[m](t(X), t(s)).argmax(1).numpy() == y).mean())
            tests[n] = {"n": int(len(y)), "image_only": acc("image", S), "sensor_only": acc("sensor", S),
                        "fusion": acc("fusion", S), "fusion_shuffled_sensors": acc("fusion", S_shuf),
                        "fusion_uninformative_sensors": acc("fusion", S_none)}
        print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tests[n].items()}, flush=True)
    results["test"] = tests
    (a.out / "multimodal_metrics.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--weights", type=Path, help="GAP spiking CNN weights")
    f.add_argument("--converted", type=Path, help="whole converted spiking ResNet-18 (eval_field.py --save-converted)")
    f.add_argument("--timesteps", type=int, default=128, help="converted network steps")
    f.add_argument("--pv-train", type=int, default=2000)
    f.add_argument("--pv-val", type=int, default=500)
    f.add_argument("--pv-test", type=int, default=1000, help="random sample of the lab test set (0 = all 2,734)")
    tr = sub.add_parser("train")
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cmd_features(a) if a.cmd == "features" else cmd_train(a)


if __name__ == "__main__":
    main()
