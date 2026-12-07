"""Étape 2 — Téléchargement d'une vidéo source et extraction de ses métadonnées.

Télécharge la vidéo (720p max par défaut) avec yt-dlp dans ``data/raw/`` sous le nom
``<video_id>.mp4``, puis écrit ``data/raw/<video_id>.meta.json`` contenant la durée,
les fps et la résolution mesurés par ffprobe sur le fichier réellement téléchargé,
ainsi que les métadonnées YouTube utiles à la traçabilité.

Usage :
    python -m src.download https://www.youtube.com/watch?v=CNDv4MzYW7c
    python -m src.download <url> --height 720 --out data/raw
    python -m src.download <url> --meta-only   # recalcule meta.json sans re-télécharger
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import yt_dlp

ROOT = Path(__file__).resolve().parents[1]


def format_selector(height: int) -> str:
    """Meilleur flux vidéo H.264/mp4 <= height + meilleur audio m4a, avec replis."""
    return (
        f"bestvideo[height<={height}][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"best[height<={height}][ext=mp4]/"
        f"best[height<={height}]"
    )


def download(url: str, out_dir: Path, height: int) -> tuple[Path, dict]:
    """Télécharge la vidéo et renvoie (chemin du fichier, info dict yt-dlp)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": format_selector(height),
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "continuedl": True,
        "retries": 10,
        "fragment_retries": 10,
        "quiet": False,
        "noprogress": False,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    path = out_dir / f"{info['id']}.mp4"
    if not path.exists():
        raise FileNotFoundError(f"Fichier attendu introuvable : {path}")
    return path, info


def fetch_info(url: str) -> dict:
    """Récupère les métadonnées YouTube sans télécharger."""
    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as ydl:
        return ydl.extract_info(url, download=False)


def probe(path: Path) -> dict:
    """Durée, fps, résolution et codecs mesurés par ffprobe sur le fichier local."""
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    data = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    fps = Fraction(video["avg_frame_rate"])
    duration = float(data["format"]["duration"])
    return {
        "duration_s": round(duration, 3),
        "duration_hms": f"{int(duration // 3600)}:{int(duration % 3600 // 60):02d}:{duration % 60:06.3f}",
        "fps": round(float(fps), 6),
        "fps_fraction": f"{fps.numerator}/{fps.denominator}",
        "r_frame_rate": video.get("r_frame_rate"),
        "nb_frames": int(video["nb_frames"]) if video.get("nb_frames") else None,
        "width": int(video["width"]),
        "height": int(video["height"]),
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name") if audio else None,
        "size_bytes": int(data["format"]["size"]),
    }


def build_meta(path: Path, info: dict, url: str) -> dict:
    return {
        "video_id": info["id"],
        "source_url": url,
        "webpage_url": info.get("webpage_url"),
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "upload_date": info.get("upload_date"),
        "format_id": info.get("format_id"),
        "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        **probe(path),
        "downloaded_with": f"yt-dlp {yt_dlp.version.__version__}",
        "meta_created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--meta-only", action="store_true", help="ne pas télécharger, recalculer meta.json")
    args = p.parse_args(argv)

    if args.meta_only:
        info = fetch_info(args.url)
        path = args.out / f"{info['id']}.mp4"
    else:
        path, info = download(args.url, args.out, args.height)

    meta = build_meta(path, info, args.url)
    meta_path = args.out / f"{info['id']}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\n→ {meta_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
