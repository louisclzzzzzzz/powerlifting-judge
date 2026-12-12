"""Page HTML qui regroupe les sorties de `src.pose_viz` (galerie des vues + vidéos annotées).

    python -m src.pose_viz html   # → data/frames/pose_viz/index.html
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

CLIPS = {
    "chemnitz2025": [
        ("CNDv4MzYW7c_sq_005", "Valide à l'unanimité. Remontée régulière, vitesse toujours positive. Mais la profondeur "
         "mesurée reste négative : de face, la caméra est plus haute que les hanches, et la règle de profondeur "
         "refuse cet essai à tort."),
        ("CNDv4MzYW7c_sq_045", "Refus, 3 cartons jaunes (essai non terminé). Après le point bas, la hanche redescend "
         "(flèche rouge, vitesse −1,2) puis remonte jusqu'en haut : seule la règle de redescente le voit."),
        ("CNDv4MzYW7c_sq_015", "Refus, 3 cartons jaunes (aide des suiveurs). Remontée bloquée à 52 %, genou à 138° : "
         "échec franc, signalé par la règle de remontée et par celle de redescente."),
        ("1wQjFCpjhyQ_sq_070", "Refus, 3 cartons rouges (profondeur). Mesuré à −0,40, comme beaucoup d'essais valides "
         "filmés de face : sous cet angle, la profondeur ne se lit pas."),
    ],
    "druskininkai2026": [
        ("JEVTczyf45w_sq_001", "Valide. Le suiveur arrière est collé à l'athlète, mais le squelette reste sur la bonne "
         "personne et la vitesse reste positive pendant la remontée."),
        ("JEVTczyf45w_sq_025", "Refus, 3 cartons jaunes. La hanche redescend pendant la remontée (vitesse −1,15) : "
         "redescente détectée."),
        ("QVjeY204Pxc_sq_015", "Refus, 2 cartons rouges (profondeur). Mesure −0,32, dans la plage des essais valides : "
         "illisible en oblique."),
        ("JEVTczyf45w_sq_013", "Valide, mais faux refus. Vers 4,5 s, le squelette saute quelques images de l'athlète au "
         "suiveur arrière : la courbe de vitesse fait un pic, interprété comme une redescente."),
    ],
    "reno2026": [
        ("9ukzMorOT9g_sq_033", "Valide à l'unanimité. Hanche sous le genou au point bas (profondeur +0,05, cuisse +9°)."),
        ("9ukzMorOT9g_sq_061", "Refus, 2 arbitres « not deep ». Hanche au-dessus du genou (−0,15, cuisse −19°) : bien "
         "mesuré."),
        ("9ukzMorOT9g_sq_057", "Valide à l'unanimité, mais mesuré aussi haut que _061 (−0,17). En 2D, l'écart entre "
         "centres articulaires et repères des arbitres (pli de la hanche, sommet du genou) égale la marge décisive."),
        ("9ukzMorOT9g_sq_048", "Refus, essai non terminé. Remontée à 63 %, genou à 150°, redescente à −1,66 : les deux "
         "règles de fin le signalent."),
    ],
}

READ = {
    "chemnitz2025": "Caméra de face, un peu au-dessus des hanches, avec des gros plans. La vitesse de la hanche se lit "
                    "bien ; la profondeur, non.",
    "druskininkai2026": "Caméra en oblique avant gauche, fixe pendant le mouvement. Le suiveur arrière chevauche souvent "
                        "l'athlète au point bas.",
    "reno2026": "Caméra fixe de trois-quarts, proche du profil. La profondeur se lit : elle suit le nombre d'arbitres "
                "qui signalent « not deep ».",
}

LEGEND = """<table>
<tr><th>Élément</th><th>Ce que c'est</th><th>Règle associée</th></tr>
<tr><td><span class="sw" style="background:#46c846"></span>squelette vert</td><td>l'athlète choisi automatiquement (prise de barre, position centrale, épaules les plus basses, continuité du tronc) ; les autres personnes sont en gris</td><td>—</td></tr>
<tr><td><span class="sw" style="background:#ff8c00"></span>ligne orange · <span class="sw" style="background:#1e82ff"></span>ligne bleue</td><td>hauteur du centre des hanches et du centre des genoux</td><td>—</td></tr>
<tr><td>trait vertical « profondeur »</td><td>(y hanche − y genou) / longueur du tibia ; positif (vert) = hanche sous le genou, négatif (rouge) = au-dessus</td><td><b>Profondeur</b> : refus si le maximum autour du point bas est &lt; 0</td></tr>
<tr><td><span class="sw" style="background:#ffd700"></span>arc jaune « genou »</td><td>angle hanche-genou-cheville en 2D, sur la jambe la mieux détectée</td><td><b>Remontée</b> : refus si l'angle maximal après le point bas est &lt; 150° (165° = verrouillé)</td></tr>
<tr><td>pointillé blanc « cuisse »</td><td>angle de la cuisse sous l'horizontale ; n'a de sens que de profil (de face, la cuisse paraît raccourcie)</td><td>—</td></tr>
<tr><td>flèche « v »</td><td>vitesse verticale de la hanche, en tibias par seconde (vers le haut = la hanche monte) ; rouge si &lt; −0,5 pendant la remontée</td><td><b>Redescente</b> : refus si la vitesse minimale pendant la remontée est &lt; −0,5</td></tr>
<tr><td>« % regagné »</td><td>part de la descente regagnée après le point bas (hauteur de hanche)</td><td><b>Remontée</b> : refus si &lt; 85 %</td></tr>
</table>
<p class="note">Les courbes à droite se tracent en même temps que la vidéo : tirets rouges = seuils des règles, pointillé gris = point bas, bandes grises = coupes de caméra. Le panneau du bas n'utilise que ce qui est déjà passé (« … » tant que la valeur n'est pas connue). Chaque vidéo finit sur 2 s figées avec le verdict des règles.</p>"""

CSS = """
body{font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#fafafa;color:#222}
main{max-width:1180px;margin:0 auto;padding:24px 28px 80px}
h1{font-size:26px;margin:8px 0 4px} h2{margin-top:44px;border-bottom:1px solid #ddd;padding-bottom:6px} h3{margin:30px 0 6px}
.lead{color:#555;margin:0 0 12px} code{font-size:13px;background:#eee;padding:1px 5px;border-radius:4px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px}
figure{margin:0;background:#fff;border:1px solid #e3e3e3;border-radius:8px;overflow:hidden}
figure img{width:100%;display:block} figcaption{padding:6px 10px;font-size:13px;color:#555}
.vcard{background:#fff;border:1px solid #e3e3e3;border-radius:10px;margin:14px 0 22px;overflow:hidden}
.vcard video{width:100%;display:block;background:#000} .vcard p{margin:6px 14px 14px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 14px 0}
.chip{font-size:12.5px;padding:2px 9px;border-radius:12px;font-weight:600}
.ok{background:#e3f5e6;color:#1d7a33} .ko{background:#fde6e4;color:#b3261e}
.agree{background:#eef;color:#336} .disagree{background:#fff1d6;color:#8a5a00}
.speed{margin-left:auto;font-size:13px;color:#666}
.speed button{border:1px solid #ccc;background:#f6f6f6;border-radius:5px;padding:1px 8px;cursor:pointer}
.speed button.on{background:#333;color:#fff}
table{border-collapse:collapse;background:#fff;width:100%} td,th{border:1px solid #e3e3e3;padding:7px 10px;text-align:left;vertical-align:top}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px} .note{color:#555}
nav a{margin-right:16px}
"""

JS = """
document.querySelectorAll('.vcard').forEach(c => {
  const v = c.querySelector('video');
  c.querySelectorAll('.speed button').forEach(b => b.onclick = () => {
    v.playbackRate = +b.dataset.r;
    c.querySelectorAll('.speed button').forEach(x => x.classList.toggle('on', x === b));
    if (v.paused) v.play();
  });
});
"""

LAB = {"depth": "profondeur", "not_finished": "non terminé", "downward": "redescente"}


def chips(r) -> str:
    rules = [LAB[n] for n in LAB if r[f"rule_{n}"]]
    good = r["result"] == "good"
    agree = good == (not rules)
    return (f'<span class="chip {"ok" if good else "ko"}">Officiel : {"VALIDE" if good else "REFUSÉ"}</span>'
            f'<span class="chip {"ok" if not rules else "ko"}">Règles : '
            f'{"REFUS (" + ", ".join(rules) + ")" if rules else "VALIDE"}</span>'
            f'<span class="chip {"agree" if agree else "disagree"}">{"accord" if agree else "désaccord"}</span>')


def build(out_dir: Path, feats: pd.DataFrame, views_names: dict[str, str]) -> Path:
    views = json.loads((out_dir / "views.json").read_text()) if (out_dir / "views.json").exists() else {}
    gal = []
    for bc, name in views_names.items():
        cards = [f'<figure><a href="vue_{vid}.jpg" target="_blank"><img src="vue_{vid}.jpg" loading="lazy"></a>'
                 f'<figcaption>vidéo <code>{vid}</code> · essai <code>{cid.split("_sq_")[1]}</code> au point bas</figcaption></figure>'
                 for vid, cid in sorted(views.items()) if feats.loc[cid, "broadcast"] == bc]
        gal.append(f'<h3>{html.escape(name)}</h3><p class="lead">{html.escape(READ[bc])}</p>'
                   f'<div class="gallery">{"".join(cards)}</div>')
    vids = []
    for bc, items in CLIPS.items():
        cards = []
        for cid, txt in items:
            if not (out_dir / f"{cid}.mp4").exists():
                continue
            cards.append(
                f'<div class="vcard"><video src="{cid}.mp4" poster="{cid}_bas.jpg" controls preload="none" playsinline></video>'
                f'<div class="bar"><code>{cid}</code>{chips(feats.loc[cid])}<span class="speed">vitesse '
                '<button data-r="0.25">¼×</button><button data-r="0.5">½×</button><button data-r="1">1×</button>'
                f'</span></div><p>{html.escape(txt)}</p></div>')
        vids.append(f'<h3>{html.escape(views_names[bc])}</h3>' + "".join(cards))
    page = (
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">'
        '<title>PL-Judge · squelettes et métriques</title><style>' + CSS + '</style></head><body><main>'
        '<h1>PL-Judge · ce que voit la baseline squelette</h1>'
        '<p class="lead">Pose 2D (YOLOX-m + RTMPose-m, 17 points) sur les clips de squat, athlète choisi '
        'automatiquement, puis trois règles géométriques à seuils fixés à l\'avance. Trois retransmissions, trois '
        'positions de caméra.</p>'
        '<nav><a href="#vues">Positions de caméra</a><a href="#legende">Ce qui est mesuré</a>'
        '<a href="#videos">Vidéos</a></nav>'
        '<h2 id="vues">1. Les positions de caméra</h2>'
        '<p class="lead">Un bon essai par vidéo source, au point bas détecté automatiquement. Cliquer pour agrandir.</p>'
        + "".join(gal) +
        '<h2 id="legende">2. Ce qui est dessiné et mesuré</h2>' + LEGEND +
        '<h2 id="videos">3. Vidéos annotées</h2>'
        '<p class="lead">À gauche, l\'athlète en gros plan avec les mesures ; en haut à droite, l\'image entière ; '
        'en bas à droite, les courbes qui se tracent en direct. Les boutons ¼× et ½× ralentissent la lecture.</p>'
        + "".join(vids) + '</main><script>' + JS + '</script></body></html>')
    out = out_dir / "index.html"
    out.write_text(page)
    return out
