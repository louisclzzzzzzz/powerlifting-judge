"""Planche des changements de choix d'athlète (rouge = avant, vert = après) : logs/athlete_compare_sheet.jpg
Usage : python scripts/athlete_sheet.py commonwealth2026=8 reno2026=8 ..."""
import sys
import numpy as np, pandas as pd, cv2
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
c = pd.read_csv(ROOT / "logs/athlete_compare.csv"); ch = c[c.sel_avant != c.sel_apres]
ds = pd.read_csv(ROOT / "data/annotations/squats_v7.csv").set_index("clip_id")
want = dict(a.split("=") for a in sys.argv[1:])
rng = np.random.default_rng(2)
pick = []
for b, g in ch.groupby("broadcast"):
    pick += list(g.clip_id.values[rng.permutation(len(g))[:int(want.get(b, 2))]])
tiles = []
for cid in pick:
    r = ds.loc[cid]; tb = r.t_bottom - r.t_start
    z = dict(np.load(ROOT / f"data/features/pose/{cid}.npz")); t = z["t"].astype(float); i = int(np.argmin(np.abs(t - tb)))
    row = c[c.clip_id == cid].iloc[0]
    cap = cv2.VideoCapture(str(ROOT / f"data/clips/{cid}.mp4")); cap.set(cv2.CAP_PROP_POS_MSEC, t[i] * 1000); ok, img = cap.read(); cap.release()
    sx = img.shape[1] / z["size"][0]; sy = img.shape[0] / z["size"][1]
    for p, col, w in ((int(row.sel_avant), (0, 0, 255), 6), (int(row.sel_apres), (0, 255, 0), 3)):
        if p < 0: continue
        x1, y1, x2, y2 = (z["bbox"][i, p, :4] * [sx, sy, sx, sy]).astype(int); cv2.rectangle(img, (x1, y1), (x2, y2), col, w)
    img = cv2.resize(img, (480, 270)); cv2.putText(img, f"{cid} {r.broadcast}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    tiles.append(img)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(ROOT / "logs/athlete_compare_sheet.jpg"), np.concatenate([np.concatenate(tiles[k:k + 4], 1) for k in range(0, len(tiles), 4)], 0))
print(len(pick))
