"""Juge de profondeur, étape 1.7 : réentraîner les derniers blocs de V-JEPA 2 (PLAN_PROFONDEUR.md).

But : mieux tenir sur une compétition jamais vue (validation par retransmission), là où la sonde
attentive gelée tombe à 0,68.

Principe (pour tenir en une nuit sur MPS) :
- `cache` : recadrages s3, 16 images sur les 2 s (8 pas de temps × 16 × 16 = 2 048 jetons),
  passés une fois dans les 24 − K premiers blocs gelés ; on garde l'entrée du bloc 24 − K
  (float16, [2048, 1024], ~4 Mo par essai) dans data/features/vjepa2/vitl-depth-s3-f16-l<24-K>/.
- `train` : pour chaque pli, copie fraîche des K derniers blocs + normalisation finale, plus la
  même tête attentive que `depth_judge attn` (une requête apprise, perte refus + n_depth).
  Taux d'apprentissage : blocs 1e-5, tête 3e-4. Augmentation : retournement horizontal des
  jetons (miroir gauche-droite). `--freeze` garde les blocs gelés : témoin à 16 images.
  Sortie au format des sondes attentives, donc lue par `depth_judge eval` :
      data/predictions/depth_attn__vitl-depth-s3-f16-ft<K>[-gel]__<jeu>.oof.csv

Commandes (venv .venv-mlx, depuis pl-judge/) :
    python -m src.depth_finetune cache [--blocks 2] [--limit N]
    python -m src.depth_finetune train [--blocks 2] [--epochs 6] [--cv broadcast] [--freeze] [--limit N]
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.depth_judge import PRED, REPO, crop_dirs, folds, load, metrics

SCALE = 3.0
NF = 16
LAYERS = 24


def cache_dir(k: int) -> Path:
    from src.depth_judge import FEAT
    return FEAT / "vjepa2" / f"vitl-depth-s3-f{NF}-l{LAYERS - k}"


def read_frames(src: Path) -> np.ndarray:
    import cv2
    cap = cv2.VideoCapture(str(src))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    idx = np.linspace(0, len(fr) - 1, NF).round().astype(int)
    return np.stack([fr[j] for j in idx])


def cache(dataset: str, k: int, limit: int | None) -> None:
    import torch
    from transformers import AutoModel, AutoVideoProcessor
    df = load(dataset)
    if limit:
        df = df.head(limit)
    vid, _ = crop_dirs(SCALE)
    out = cache_dir(k)
    out.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoVideoProcessor.from_pretrained(REPO)
    enc = AutoModel.from_pretrained(REPO, dtype=torch.float16).to(dev).eval()
    layers = enc.encoder.layer[: LAYERS - k]
    t0 = time.time()
    n = 0
    for i, r in enumerate(df.itertuples()):
        dst, src = out / f"{r.clip_id}.npy", vid / f"{r.clip_id}.mp4"
        if dst.exists() or not src.exists():
            continue
        x = proc(torch.from_numpy(read_frames(src)).permute(0, 3, 1, 2), return_tensors="pt")
        with torch.no_grad():
            h = enc.encoder.embeddings(x["pixel_values_videos"].to(dev, torch.float16))
            for lay in layers:
                h = lay(h, None)[0]
        np.save(dst, h[0].cpu().numpy().astype(np.float16))
        n += 1
        if n % 100 == 0:
            print(f"[{i + 1:>4}/{len(df)}] {(time.time() - t0) / n:.2f} s/essai", flush=True)
    print(f"fini : {n} essais en {time.time() - t0:.0f} s", flush=True)


def train(dataset: str, k: int, epochs: int, cvs: list[str], freeze: bool, limit: int | None,
          batch: int = 8) -> None:
    import torch
    from torch import nn
    from transformers import AutoModel
    stem = Path(dataset).stem
    df = load(dataset)
    if limit:
        df = df.head(limit).copy()
    d = cache_dir(k)
    have = np.array([(d / f"{c}.npy").exists() for c in df.clip_id])
    df.loc[~have, "in_pop"] = False
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"{int(df.in_pop.sum())} essais dans la population, cache {d.name}", flush=True)
    X = {i: np.load(d / f"{df.clip_id[i]}.npy", mmap_mode="r") for i in np.flatnonzero(have)}
    yb = torch.tensor(df.y_depth.values, dtype=torch.float32)
    yn = torch.tensor(df.n_depth.values / 3.0, dtype=torch.float32)

    base = AutoModel.from_pretrained(REPO, dtype=torch.float32)
    blocks0 = nn.ModuleList([base.encoder.layer[j] for j in range(LAYERS - k, LAYERS)])
    norm0 = base.encoder.layernorm
    side = int(round(np.sqrt(X[next(iter(X))].shape[0] // (NF // 2))))   # 16 jetons de côté

    class Net(nn.Module):
        def __init__(self, dim=1024, h=256, heads=4, p=0.2):
            super().__init__()
            self.blocks, self.fnorm = copy.deepcopy(blocks0), copy.deepcopy(norm0)
            self.norm, self.proj = nn.LayerNorm(dim), nn.Linear(dim, h)
            self.q = nn.Parameter(torch.randn(1, 1, h) * 0.02)
            self.att = nn.MultiheadAttention(h, heads, dropout=p, batch_first=True)
            self.drop, self.out = nn.Dropout(p), nn.Linear(h, 2)

        def forward(self, x):
            for b in self.blocks:
                x = b(x, None)[0]
            z = self.proj(self.norm(self.fnorm(x)))
            o, _ = self.att(self.q.expand(len(x), -1, -1), z, z)
            return self.out(self.drop(o[:, 0]))

    def batch_x(ids, flip=False):
        x = torch.from_numpy(np.stack([np.asarray(X[i], dtype=np.float32) for i in ids]))
        if flip:   # miroir gauche-droite sur la grille de jetons [T, H, W]
            x = x.view(len(ids), -1, side, side, x.shape[-1]).flip(3).reshape(len(ids), -1, x.shape[-1])
        return x.to(dev)

    name = f"vitl-depth-s3-f{NF}-ft{k}" + ("-gel" if freeze else "")
    out = PRED / f"depth_attn__{name}__{stem}.oof.csv"
    res = pd.DataFrame({"clip_id": df.clip_id})
    if out.exists() and not limit:   # garder les colonnes d'une autre validation déjà calculée
        old = pd.read_csv(out)
        res = res.merge(old[["clip_id"] + [c for c in old if c.endswith(tuple(f"__{v}" for v in ("athlete", "broadcast") if v not in cvs))]],
                        on="clip_id", how="left")
    t0 = time.time()
    for cv in cvs:
        pb, pn = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for fi, (tr, te) in enumerate(folds(df, cv)):
            torch.manual_seed(fi)
            m = Net().to(dev)
            if freeze:
                for p_ in list(m.blocks.parameters()) + list(m.fnorm.parameters()):
                    p_.requires_grad = False
            head = [p_ for n_, p_ in m.named_parameters() if not n_.startswith(("blocks", "fnorm"))]
            groups = [{"params": head, "lr": 3e-4}]
            if not freeze:
                groups.append({"params": list(m.blocks.parameters()) + list(m.fnorm.parameters()), "lr": 1e-5})
            opt = torch.optim.AdamW(groups, weight_decay=0.05)
            pos = float(yb[tr].sum())
            pw = torch.tensor((len(tr) - pos) / max(pos, 1.0), device=dev)
            rng = np.random.default_rng(fi)
            for ep in range(epochs):
                m.train()
                tot = 0.0
                for b in np.array_split(rng.permutation(tr), max(1, len(tr) // batch)):
                    o = m(batch_x(b, flip=bool(rng.integers(2))))
                    loss = (nn.functional.binary_cross_entropy_with_logits(o[:, 0], yb[b].to(dev), pos_weight=pw)
                            + nn.functional.mse_loss(o[:, 1], yn[b].to(dev)))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += float(loss) * len(b)
                print(f"  {cv} pli {fi + 1} époque {ep + 1}/{epochs} perte {tot / len(tr):.3f} "
                      f"({(time.time() - t0) / 60:.0f} min)", flush=True)
            m.eval()
            with torch.no_grad():
                o = torch.cat([m(batch_x(b)).cpu() for b in np.array_split(te, max(1, len(te) // 16))])
            pb[te], pn[te] = torch.sigmoid(o[:, 0]).numpy(), o[:, 1].numpy() * 3.0
            print(f"{cv} pli {fi + 1} : {len(tr)} entraînement, {len(te)} test", flush=True)
            del m, opt
            if dev == "mps":
                torch.mps.empty_cache()
        res[f"p__{cv}"], res[f"n__{cv}"] = pb.round(4), pn.round(4)
        print(cv, metrics(df, pb, prob=True), "n_depth :", metrics(df, pn)["M1_auc"], flush=True)
        res.to_csv(out, index=False)          # écrit après chaque CV : rien de perdu si arrêt à 7 h
    print(out, flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="squats_v7.csv")
    p.add_argument("--blocks", type=int, default=2, help="nombre de derniers blocs réentraînés")
    p.add_argument("--limit", type=int, default=None, help="essais (test rapide)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cache")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--cv", default="broadcast", choices=["broadcast", "athlete", "both"])
    t.add_argument("--freeze", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "cache":
        cache(a.dataset, a.blocks, a.limit)
    else:
        cvs = ["broadcast", "athlete"] if a.cv == "both" else [a.cv]
        train(a.dataset, a.blocks, a.epochs, cvs, a.freeze, a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
