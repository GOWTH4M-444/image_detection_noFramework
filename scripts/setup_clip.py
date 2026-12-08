"""Bootstrap and verify Pure-NumPy CLIP assets for local and Render deployments.

Runs during Render's build step (`python scripts/setup_clip.py`) with zero PyTorch/TensorFlow.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
CLIP_DIR = ROOT_DIR / "checkpoints" / "clip"
REQUIRED_TINY_FILES = ("config.json", "vocab.json", "merges.txt")
WEIGHTS_NAME = "clip_vit_b32.npz"
MIN_WEIGHTS_BYTES = 200_000_000  # ~303 MB expected


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "pure-math-vision-setup/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp_path.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


def ensure_clip_assets(warm_cache: bool = False) -> Path:
    CLIP_DIR.mkdir(parents=True, exist_ok=True)

    for fname in REQUIRED_TINY_FILES:
        fpath = CLIP_DIR / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing required CLIP tokenizer/config file: {fpath}. "
                "Commit checkpoints/clip/{config.json,vocab.json,merges.txt} to the repository."
            )

    weights_path = CLIP_DIR / WEIGHTS_NAME

    # Optional persistent disk directory on Render (e.g. CLIP_PERSIST_DIR=/var/data/clip)
    persist_dir = os.environ.get("CLIP_PERSIST_DIR", "").strip()
    if not weights_path.exists() and persist_dir:
        candidate = Path(persist_dir) / WEIGHTS_NAME
        if candidate.exists() and candidate.stat().st_size >= MIN_WEIGHTS_BYTES:
            print(f"Linking persisted weights {candidate} -> {weights_path}")
            shutil.copy2(candidate, weights_path)

    weights_url = os.environ.get("CLIP_WEIGHTS_URL", "").strip()
    if (not weights_path.exists() or weights_path.stat().st_size < MIN_WEIGHTS_BYTES) and weights_url:
        _download_file(weights_url, weights_path)
        if persist_dir:
            persist_dest = Path(persist_dir) / WEIGHTS_NAME
            persist_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(weights_path, persist_dest)

    if not weights_path.exists() or weights_path.stat().st_size < MIN_WEIGHTS_BYTES:
        raise RuntimeError(
            f"{weights_path} is missing or incomplete (< 200 MB).\n"
            "Fix for Render / fresh clones:\n"
            "  1) Upload checkpoints/clip/clip_vit_b32.npz (303.25 MB) to a GitHub Release or object store,\n"
            "     and set env var CLIP_WEIGHTS_URL=<direct-download-url> in Render.\n"
            "  2) OR track checkpoints/clip/clip_vit_b32.npz with Git LFS and remove it from .gitignore."
        )

    print(
        f"Verified Pure-NumPy CLIP weights: {weights_path} "
        f"({weights_path.stat().st_size / 1e6:.2f} MB)"
    )

    if warm_cache or not (CLIP_DIR / "default_labels_cache.npz").exists():
        sys.path.insert(0, str(ROOT_DIR))
        from nn_core.clip_numpy import PureNumpyCLIP

        clip = PureNumpyCLIP(CLIP_DIR)
        clip.warm_and_save_default_cache()
        print(f"Verified 84-class label embedding cache: {CLIP_DIR / 'default_labels_cache.npz'}")

    return weights_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or fetch Pure-NumPy CLIP ViT-B/32 weights.")
    parser.add_argument(
        "--warm-cache",
        action="store_true",
        help="Also verify/regenerate checkpoints/clip/default_labels_cache.npz.",
    )
    args = parser.parse_args()
    ensure_clip_assets(warm_cache=args.warm_cache)


if __name__ == "__main__":
    main()
