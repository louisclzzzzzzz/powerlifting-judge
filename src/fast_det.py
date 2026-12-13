"""Détecteur de personnes YOLOX-m (rtmlib) accéléré par CoreML (GPU du Mac).

Le modèle ONNX de rtmlib contient une NMS à forme dynamique que CoreML refuse. On coupe le graphe
juste avant (sorties « 1436 » = boîtes x1 y1 x2 y2 en pixels d'entrée, « 1438 » = scores
objet × classe, 80 classes COCO) et on refait la NMS en numpy / OpenCV. Résultat identique au
modèle complet sur CPU (contrôle : `python -m src.fast_det check <clip.mp4>`), ~15 fois plus rapide
(13 ms contre 200 ms par image 640²).
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import cv2
import numpy as np

# MLProgram sur CPU + GPU : calcul en float32, résultats identiques au CPU. Le Neural Engine
# (réglage par défaut « ALL » de rtmlib device="mps") calcule en float16 : sur la pose, 1 % des
# points s'écartaient alors de plus de 5 % de la hauteur de la personne.
COREML = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}),
          "CPUExecutionProvider"]
CKPT = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints"
# Paramètres de la NMS intégrée au modèle complet (constantes du graphe) : top 5 000 par score max,
# NMS par classe (IoU 0,65, score ≥ 0,01, 200 boîtes max), puis rtmlib garde score > 0,3 quelle que
# soit la classe (det_mode « human » ne filtre pas les classes).
TOPK, NMS_IOU, NMS_MIN, MAX_OUT, SCORE_THR = 5000, 0.65, 0.01, 200, 0.3


def _cut_model() -> Path:
    src = Path(glob.glob(str(CKPT / "yolox_m_8xb8-300e_humanart-*.onnx"))[0])
    if src.name.endswith("_nonms.onnx"):
        return src
    out = src.with_name(src.stem + "_nonms.onnx")
    if not out.exists():
        import onnx
        from onnx.utils import extract_model
        inp = onnx.load(str(src)).graph.input[0].name
        extract_model(str(src), str(out), [inp], ["1436", "1438"])
    return out


def coreml_pose(pose_model):
    """Remplace la session onnxruntime d'un RTMPose (rtmlib) par une session CoreML exacte."""
    import onnxruntime as ort
    path = glob.glob(str(CKPT / "rtmpose-m_simcc-body7_pt-body7_420e-*.onnx"))[0]
    pose_model.session = ort.InferenceSession(path, providers=COREML)
    return pose_model


class FastYOLOX:
    def __init__(self, input_size=(640, 640), coreml: bool = True):
        import onnxruntime as ort
        path = _cut_model()
        prov = COREML if coreml else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(path), providers=prov)
        self.inp = self.sess.get_inputs()[0].name
        self.size = input_size

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        r = min(self.size[0] / h, self.size[1] / w)
        pad = np.full((self.size[0], self.size[1], 3), 114, np.uint8)
        pad[:int(h * r), :int(w * r)] = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        x = np.ascontiguousarray(pad.transpose(2, 0, 1), dtype=np.float32)[None]
        boxes, scores = self.sess.run(None, {self.inp: x})
        b, sc = boxes[0] / r, scores[0]               # [N, 4], [N, 80]
        top = np.argsort(-sc.max(1))[:TOPK]
        b, sc = b[top], sc[top]
        cls = sc.argmax(1)
        s = sc[np.arange(len(sc)), cls]
        keep = s > SCORE_THR                           # le filtre final de rtmlib, appliqué plus tôt
        b, s, cls = b[keep], s[keep], cls[keep]
        if not len(b):
            return np.zeros((0, 4), np.float32)
        # NMS par classe ; une boîte n'est comparée qu'aux boîtes de sa classe la plus probable
        # (la NMS ONNX voit toutes les classes, mais au-delà de 0,3 une boîte n'en a qu'une)
        idx = cv2.dnn.NMSBoxesBatched([[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in b],
                                      s.tolist(), cls.tolist(), SCORE_THR, NMS_IOU)
        idx = np.array(idx).reshape(-1)[:MAX_OUT]
        return b[idx[np.argsort(-s[idx])]].astype(np.float32)


def check(clip: str) -> None:
    from rtmlib import YOLOX
    from rtmlib.tools.solution.body import Body
    m = Body.MODE["balanced"]
    ref = YOLOX(m["det"], model_input_size=m["det_input_size"], backend="onnxruntime", device="cpu")
    fast = FastYOLOX()
    cap = cv2.VideoCapture(clip)
    worst, n = 0.0, 0
    for i in range(0, 300, 15):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        if not ok:
            break
        a, b = np.asarray(ref(img)).reshape(-1, 4), fast(img)
        if len(a) != len(b):
            print(f"image {i} : {len(a)} boîtes (CPU) contre {len(b)} (CoreML)")
            continue
        a, b = a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])]
        worst = max(worst, float(np.abs(a - b).max()) if len(a) else 0.0)
        n += 1
    print(f"{n} images identiques en nombre de boîtes ; écart max des coordonnées {worst:.2f} px")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        check(sys.argv[2])
