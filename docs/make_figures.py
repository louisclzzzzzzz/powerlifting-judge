"""Génère les figures de DONNEES.md à partir des CSV/JSON du projet.

Usage (depuis pl-judge/, venv .venv-mlx) : python docs/make_figures.py
Sorties : docs/img/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)

GOOD, BAD, GREY = "#2e8b57", "#d1495b", "#8d99ae"
BC = {"chemnitz2025": "#3a6ea5", "druskininkai2026": "#e08e0b", "reno2026": "#7b5ea7"}
BC_LABEL = {
    "chemnitz2025": "Chemnitz 2025 (Mondial)",
    "druskininkai2026": "Druskininkai 2026 (Mondial)",
    "reno2026": "Reno 2026 (Masters, profil)",
}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "savefig.facecolor": "white"})

d = pd.read_csv(ROOT / "data/annotations/squats_v1.csv")
d["res"] = d.result.fillna("unknown")


# ---------------------------------------------------------------- 1. clips par vidéo
def fig_par_video() -> None:
    g = d.groupby(["video_id", "broadcast"]).res.value_counts().unstack(fill_value=0).reset_index()
    for c in ("good", "no_lift", "unknown"):
        if c not in g:
            g[c] = 0
    g["n"] = g.good + g.no_lift + g.unknown
    g = g.sort_values(["broadcast", "n"], ascending=[True, False]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(g))
    ax.bar(x, g.good, color=GOOD, label="good (valide)")
    ax.bar(x, g.no_lift, bottom=g.good, color=BAD, label="no_lift (refusé)")
    ax.bar(x, g.unknown, bottom=g.good + g.no_lift, color="black", label="unknown")
    for i, r in g.iterrows():
        ax.text(i, r.n + 1, int(r.n), ha="center", fontsize=8)
        ax.add_patch(plt.Rectangle((i - 0.4, -6.5), 0.8, 3, color=BC[r.broadcast], clip_on=False))
    ax.set_xticks(x, g.video_id, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Essais de squat (clips)")
    ax.set_title("973 essais annotés, par vidéo source — bandeau de couleur = retransmission")
    h = [plt.Rectangle((0, 0), 1, 1, color=BC[k]) for k in BC]
    l1 = ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.0), frameon=False)
    ax.add_artist(l1)
    ax.legend(h, [BC_LABEL[k] for k in BC], loc="upper right", frameon=False, fontsize=8)
    ax.set_ylim(0, g.n.max() * 1.12)
    fig.savefig(OUT / "fig_clips_par_video.png")
    plt.close(fig)


# ---------------------------------------------------------------- 2. équilibre par retransmission
def fig_retransmissions() -> None:
    g = d.groupby("broadcast").res.value_counts().unstack(fill_value=0)
    ath = d.groupby("broadcast").athlete.nunique()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    axes[0].pie(d.res.value_counts()[["good", "no_lift", "unknown"]],
                labels=["good\n756", "no_lift\n216", ""], colors=[GOOD, BAD, "black"],
                startangle=90, counterclock=False, wedgeprops=dict(width=0.45, edgecolor="white"),
                autopct=lambda p: f"{p:.0f} %" if p > 5 else "", pctdistance=0.78,
                textprops=dict(color="black", fontsize=9))
    axes[0].set_title("Décision officielle")
    ks = list(BC)
    axes[1].bar([BC_LABEL[k].split(" (")[0] for k in ks], [len(d[d.broadcast == k]) for k in ks],
                color=[BC[k] for k in ks])
    for i, k in enumerate(ks):
        n = len(d[d.broadcast == k])
        axes[1].text(i, n + 8, f"{n}\n({ath[k]} athlètes)", ha="center", fontsize=8)
    axes[1].set_title("Essais par retransmission")
    axes[1].set_ylim(0, 560)
    axes[1].tick_params(axis="x", labelsize=8)
    rate = [g.loc[k, "no_lift"] / g.loc[k].sum() * 100 for k in ks]
    axes[2].bar([BC_LABEL[k].split(" (")[0] for k in ks], rate, color=[BC[k] for k in ks])
    for i, v in enumerate(rate):
        axes[2].text(i, v + 0.6, f"{v:.0f} %", ha="center", fontsize=9)
    axes[2].set_title("Part de refus")
    axes[2].set_ylim(0, 40)
    axes[2].tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_retransmissions.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3. motifs / lumières / cartons
def fig_labels() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    # lumières
    lt = d.lights.value_counts().head(8)
    cols = [BAD if s.count("R") >= 2 else GOOD if s.count("R") == 0 else "#e0a458" for s in lt.index]
    axes[0].barh(lt.index[::-1], lt.values[::-1], color=cols[::-1])
    for i, v in enumerate(lt.values[::-1]):
        axes[0].text(v + 6, i, str(v), va="center", fontsize=8)
    axes[0].set_title("Lumières des 3 arbitres\n(W = blanc, R = rouge)")
    axes[0].set_xlim(0, 720)
    # cartons
    c = {"Rouge": d.cards.str.count("R").sum(), "Jaune": d.cards.str.count("Y").sum(),
         "Bleu": d.cards.str.count("B").sum()}
    axes[1].bar(c.keys(), c.values(), color=["#d1495b", "#f2c14e", "#3a6ea5"])
    for i, v in enumerate(c.values()):
        axes[1].text(i, v + 5, str(int(v)), ha="center", fontsize=9)
    axes[1].set_title("Cartons de motif vus\n(un par arbitre qui refuse)")
    # motifs des refus
    r = d[d.res == "no_lift"].reason.fillna("unknown").str.split("|").explode().str.split("/").str[0]
    lab = {"autre_faute_ou_essai_non_termine": "Autre faute /\nessai non\nterminé (jaune)",
           "profondeur_insuffisante": "Profondeur\ninsuff.\n(rouge)",
           "verrouillage_ou_remontee": "Verrouillage /\nremontée\n(bleu)", "unknown": "Inconnu\n(inversion\ndu jury)"}
    rc = r.value_counts()
    axes[2].bar([lab[k] for k in rc.index], rc.values, color=["#f2c14e", "#d1495b", "#3a6ea5", GREY][: len(rc)])
    for i, v in enumerate(rc.values):
        axes[2].text(i, v + 1.5, str(v), ha="center", fontsize=9)
    axes[2].set_title("Motifs attribués aux refus\n(un refus peut en cumuler)")
    axes[2].tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_labels.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4. lumières vs officiel
def fig_inversions() -> None:
    ct = pd.crosstab(d.lights_majority, d.res).reindex(index=["good", "no_lift"], columns=["good", "no_lift", "unknown"], fill_value=0)
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.imshow(ct.values, cmap="Blues")
    for i in range(2):
        for j in range(3):
            ax.text(j, i, int(ct.values[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if ct.values[i, j] > 300 else "black")
    ax.set_xticks(range(3), ["good", "no_lift", "unknown"])
    ax.set_yticks(range(2), ["≥ 2 blanches\n(good)", "≥ 2 rouges\n(no_lift)"])
    ax.set_xlabel("Décision officielle (OPL / bandeau)")
    ax.set_title("Lumières affichées vs décision officielle\n37 désaccords = 3,8 % des essais", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(OUT / "fig_lumieres_vs_officiel.png")
    plt.close(fig)


# ---------------------------------------------------------------- 5. charges et durées
def fig_charges() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for k in BC:
        axes[0].hist(d[d.broadcast == k].load_kg, bins=np.arange(80, 400, 10), alpha=0.65,
                     color=BC[k], label=BC_LABEL[k].split(" (")[0])
    axes[0].set_xlabel("Charge (kg)")
    axes[0].set_title("Charges (85 à 382,5 kg)")
    axes[0].legend(frameon=False, fontsize=7)
    a = d.groupby(["attempt", "res"]).size().unstack(fill_value=0)
    a["rate"] = a.no_lift / (a.good + a.no_lift + a.unknown) * 100
    axes[1].bar(a.index.astype(str), a.rate, color=BAD)
    for i, v in enumerate(a.rate):
        axes[1].text(i, v + 0.5, f"{v:.0f} %", ha="center")
    axes[1].set_xlabel("N° d'essai")
    axes[1].set_title("Part de refus par essai")
    axes[1].set_ylim(0, 40)
    mv = (d.t_move_end - d.t_move_start).dropna()
    axes[2].hist(mv, bins=np.arange(2, 10, 0.5), color=GREY)
    axes[2].axvline(mv.median(), color="k", ls="--")
    axes[2].text(mv.median() + 0.1, axes[2].get_ylim()[1] * 0.9, f"médiane {mv.median():.1f} s", fontsize=8)
    axes[2].set_xlabel("Durée du mouvement (s)")
    axes[2].set_title("Durée du mouvement")
    fig.tight_layout()
    fig.savefig(OUT / "fig_charges_durees.png")
    plt.close(fig)


# ---------------------------------------------------------------- 6. performances modèles
def fig_modeles() -> None:
    def r(path, feat, C, cv=None):
        s = json.load(open(ROOT / "data/predictions" / path))
        for x in s["results"]:
            if x.get("target", "official") == "official" and x["features"] == feat and x["C"] == C:
                return x["balanced_accuracy"], x["auc"]
        raise KeyError(path)

    v_a = r("vjepa2_probe__vitl__squats_v1__cv-athlete.summary.json", "mean", 0.1)
    v_b = r("vjepa2_probe__vitl__squats_v1__cv-broadcast.summary.json", "mean", 0.1)
    d_a = r("vjepa2_probe__vitl-diving48__squats_v1__cv-athlete.summary.json", "mean", 0.1)
    d_b = r("vjepa2_probe__vitl-diving48__squats_v1__cv-broadcast.summary.json", "mean", 0.1)
    rows = [  # nom, (ba, auc) CV athlète, CV retransmission
        ("Hasard / classe majoritaire", (0.50, 0.50), (0.50, 0.50)),
        ("V-JEPA 2 ViT-L + sonde\n(973 essais)", v_a, v_b),
        ("V-JEPA 2 ViT-L Diving48 + sonde\n(973 essais)", d_a, d_b),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, idx, title in zip(axes, (1, 2), ("Validation croisée par athlète", "Validation croisée par retransmission")):
        y = np.arange(len(rows))[::-1]
        ba = [t[idx][0] for t in rows]
        auc = [t[idx][1] for t in rows]
        ax.barh(y + 0.18, ba, 0.34, color="#3a6ea5", label="Précision équilibrée")
        ax.barh(y - 0.18, auc, 0.34, color="#e08e0b", label="AUC")
        for yy, a, b in zip(y, ba, auc):
            ax.text(a + 0.01, yy + 0.18, f"{a:.2f}", va="center", fontsize=8)
            ax.text(b + 0.01, yy - 0.18, f"{b:.2f}", va="center", fontsize=8)
        ax.axvline(0.5, color="k", lw=0.8, ls=":")
        ax.set_xlim(0.4, 0.95)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("0,5 = hasard")
    axes[0].set_yticks(np.arange(len(rows))[::-1], [t[0] for t in rows], fontsize=8)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Détection du refus officiel — sondes linéaires sur V-JEPA 2 (sans fine-tuning)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_modeles_vjepa.png")
    plt.close(fig)


def fig_methodes_307() -> None:
    """Comparaison sur les 307 clips d'origine (REPORT.md §7.1), identique pour chaque méthode."""
    rows = [
        ("Règle « hanche qui redescend »", 0.66, None, 0.66, None),
        ("Squelette 2D + rég. logistique", 0.67, 0.71, 0.69, 0.75),
        ("V-JEPA 2 ViT-L + sonde", 0.74, 0.79, 0.67, 0.71),
        ("Moyenne squelette + V-JEPA", 0.74, 0.81, 0.69, 0.78),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, (i_ba, i_auc), title in zip(axes, ((1, 2), (3, 4)), ("CV par athlète", "CV par retransmission")):
        y = np.arange(len(rows))[::-1]
        ba = [t[i_ba] for t in rows]
        ax.barh(y + 0.18, ba, 0.34, color="#3a6ea5", label="Précision équilibrée")
        for yy, v in zip(y, ba):
            ax.text(v + 0.01, yy + 0.18, f"{v:.2f}", va="center", fontsize=8)
        for yy, t in zip(y, rows):
            if t[i_auc] is not None:
                ax.barh(yy - 0.18, t[i_auc], 0.34, color="#e08e0b", label="AUC" if yy == y[1] else None)
                ax.text(t[i_auc] + 0.01, yy - 0.18, f"{t[i_auc]:.2f}", va="center", fontsize=8)
        ax.axvline(0.5, color="k", lw=0.8, ls=":")
        ax.set_xlim(0.4, 0.95)
        ax.set_title(title, fontsize=10)
    axes[0].set_yticks(np.arange(len(rows))[::-1], [t[0] for t in rows], fontsize=8)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Mêmes 307 clips (256 good / 51 no_lift) — squelette vs V-JEPA vs combinaison", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "fig_methodes_307.png")
    plt.close(fig)


def fig_methodes_973() -> None:
    """Squelette, V-JEPA et fusion sur les 973 essais (data/predictions/pose_baseline.csv)."""
    import pandas as pd
    r = pd.read_csv(ROOT / "data/predictions/pose_baseline.csv")

    def get(cv, feat, C):
        m = (r.cv == cv) & (r.features == feat)
        if C is not None:
            m &= np.isclose(r.C.astype(float), C)
        row = r[m].iloc[0]
        return float(row.balanced_accuracy), (None if cv == "none" else float(row.auc))

    spec = [("Règle « barre qui redescend »", "rule_downward", None, True),
            ("Squelette 2D + rég. logistique", "pose_logreg", 0.1, False),
            ("V-JEPA 2 ViT-L + sonde", "vjepa2_vitl_mean", 0.1, False),
            ("V-JEPA 2 ViT-L recadré + sonde", "vjepa2_vitl-crop_mean", 0.1, False),
            ("Fusion squelette + V-JEPA", "stack(pose + logit vjepa2_vitl)", 0.01, False),
            ("Fusion squelette + V-JEPA recadré", "stack(pose + logit vjepa2_vitl-crop)", 0.01, False)]
    rows = []
    for lab, feat, C, rule in spec:
        a = get("none", feat, None) if rule else get("athlete", feat, C)
        b = get("none", feat, None) if rule else get("broadcast", feat, C)
        rows.append((lab, a[0], a[1], b[0], b[1]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, (i_ba, i_auc), title in zip(axes, ((1, 2), (3, 4)), ("CV par athlète", "CV par retransmission")):
        y = np.arange(len(rows))[::-1]
        for yy, t in zip(y, rows):
            ax.barh(yy + 0.18, t[i_ba], 0.34, color="#3a6ea5", label="Précision équilibrée" if yy == y[0] else None)
            ax.text(t[i_ba] + 0.01, yy + 0.18, f"{t[i_ba]:.2f}", va="center", fontsize=8)
            if t[i_auc] is not None:
                ax.barh(yy - 0.18, t[i_auc], 0.34, color="#e08e0b", label="AUC" if yy == y[1] else None)
                ax.text(t[i_auc] + 0.01, yy - 0.18, f"{t[i_auc]:.2f}", va="center", fontsize=8)
        ax.axvline(0.5, color="k", lw=0.8, ls=":")
        ax.set_xlim(0.4, 0.95)
        ax.set_title(title, fontsize=10)
    axes[0].set_yticks(np.arange(len(rows))[::-1], [t[0] for t in rows], fontsize=8)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    n_bad = int((pd.read_csv(ROOT / "data/features/pose_features.csv").result == "no_lift").sum())
    fig.suptitle(f"Mêmes 973 essais ({973 - n_bad} good / {n_bad} no_lift) — squelette, V-JEPA, fusion", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_methodes_973.png")
    plt.close(fig)


# ---------------------------------------------------------------- 7. VLM
def fig_vlm() -> None:
    rows = [("Qwen 35B-A3B\n(zero-shot, sans réflexion)", 0.50, 0.067),
            ("Qwen 35B-A3B\n(zero-shot, réflexion haute)", 0.533, 0.067),
            ("Qwen 3.5-9B\n(zero-shot, frames)", 0.50, 0.0)]
    fig, ax = plt.subplots(figsize=(7, 3))
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.18, [r[1] for r in rows], 0.34, color="#3a6ea5", label="Précision équilibrée")
    ax.barh(y - 0.18, [r[2] for r in rows], 0.34, color=BAD, label="Rappel des refus")
    for yy, r in zip(y, rows):
        ax.text(r[1] + 0.01, yy + 0.18, f"{r[1]:.2f}", va="center", fontsize=8)
        ax.text(r[2] + 0.01, yy - 0.18, f"{r[2]:.2f}", va="center", fontsize=8)
    ax.axvline(0.5, color="k", lw=0.8, ls=":")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 0.8)
    ax.set_title("VLM zero-shot sur les 30 clips validés à la main\n(15 good, 15 no_lift)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(OUT / "fig_vlm_zeroshot.png")
    plt.close(fig)


# ---------------------------------------------------------------- 8. pipeline
def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.axis("off")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.4)

    def box(x, y, w, h, txt, color, fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    fc=color, ec="#333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#333", lw=1))

    src, proc, lab, out = "#dbe7f5", "#fdf0d5", "#e0f0e3", "#f3dde0"
    box(0.1, 3.2, 2.2, 0.9, "Retransmissions YouTube\n20 vidéos · 64,8 h\n(yt-dlp, 720p)", src)
    box(0.1, 1.9, 2.2, 0.9, "OpenPowerlifting\n(résultat de chaque essai\ngood / no lift)", src)
    box(0.1, 0.6, 2.2, 0.9, "Règlement IPF 2025\n(carton → motif)", src)
    box(3.1, 3.2, 2.3, 0.9, "Détection du panneau\nde lumières (3 disques\n+ cartons) → verdicts", proc)
    box(3.1, 1.9, 2.3, 0.9, "OCR du bandeau athlète\n+ alignement\nNeedleman-Wunsch", proc)
    box(3.1, 0.6, 2.3, 0.9, "Découpe des clips\n(−1 s avant les lumières,\nsans son)", proc)
    box(6.2, 3.2, 2.2, 0.9, "squats_v1.csv\n973 essais · 314 athlètes", lab)
    box(6.2, 1.9, 2.2, 0.9, "Moments clés\n(début, point bas, fin)\nrevue + pré-annotation VLM", lab)
    box(6.2, 0.6, 2.2, 0.9, "Mouvement seul\n(3–10 s) · poses 2D\nfeatures V-JEPA 2", lab)
    box(9.1, 3.2, 1.8, 0.9, "Sondes V-JEPA 2", out)
    box(9.1, 1.9, 1.8, 0.9, "Squelette 2D\n+ règles", out)
    box(9.1, 0.6, 1.8, 0.9, "VLM zero-shot\net LoRA", out)
    for yy in (3.65, 2.35, 1.05):
        arrow(2.3, yy, 3.1, yy)
        arrow(5.4, yy, 6.2, yy)
        arrow(8.4, yy, 9.1, yy)
    arrow(1.2, 3.2, 1.2, 2.8)
    arrow(1.2, 1.9, 1.2, 1.5)
    ax.text(1.2, 4.3, "Sources", ha="center", fontsize=9, weight="bold")
    ax.text(4.25, 4.3, "Traitement", ha="center", fontsize=9, weight="bold")
    ax.text(7.3, 4.3, "Données", ha="center", fontsize=9, weight="bold")
    ax.text(10, 4.3, "Modèles", ha="center", fontsize=9, weight="bold")
    fig.savefig(OUT / "fig_pipeline.png")
    plt.close(fig)


# ---------------------------------------------------------------- 9. états des sources
def fig_sources() -> None:
    # candidates.csv contient des virgules non quotées : on lit ligne à ligne
    lines = (ROOT / "data/sources/candidates.csv").read_text().splitlines()[1:]
    s = pd.DataFrame({"video_id": [x.split(",")[0] for x in lines],
                      "blocked": ["bloqué" in x for x in lines]})
    ing = set(d.video_id.unique())
    s["etat"] = np.where(s.video_id.isin(ing), "ingérée (clips + labels)",
                 np.where(s.blocked, "bloquée par YouTube", "candidate non traitée"))
    cnt = s.etat.value_counts()
    cols = {"ingérée (clips + labels)": GOOD, "bloquée par YouTube": BAD, "candidate non traitée": GREY}
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.barh(cnt.index[::-1], cnt.values[::-1], color=[cols[k] for k in cnt.index[::-1]])
    for i, v in enumerate(cnt.values[::-1]):
        ax.text(v + 0.2, i, str(v), va="center")
    ax.set_title("État des 27 vidéos du catalogue (candidates.csv)", fontsize=10)
    fig.savefig(OUT / "fig_sources.png")
    plt.close(fig)
    print(cnt.to_dict())


if __name__ == "__main__":
    for f in (fig_par_video, fig_retransmissions, fig_labels, fig_inversions, fig_charges,
              fig_modeles, fig_methodes_307, fig_methodes_973, fig_vlm, fig_pipeline, fig_sources):
        f()
        print("ok", f.__name__)
