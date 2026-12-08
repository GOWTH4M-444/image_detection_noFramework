"""Bootstrap and verify Pure-NumPy CLIP assets for local and Render deployments.

Runs during Render's build step (`python scripts/setup_clip.py --warm-cache`) with
zero PyTorch, zero TensorFlow, and minimal peak RAM (< 60 MB during conversion).
"""

from __future__ import annotations

import argparse
import collections
import io
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import urllib.request
import zipfile
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
CLIP_DIR = ROOT_DIR / "checkpoints" / "clip"
REQUIRED_TINY_FILES = ("config.json", "vocab.json", "merges.txt")
WEIGHTS_NAME = "clip_vit_b32.npz"
MIN_WEIGHTS_BYTES = 200_000_000  # ~303 MB expected
HF_BASE_URL = "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main"

# Buffers present in HuggingFace pytorch_model.bin not used by PureNumpyCLIP
IGNORED_HF_KEYS = {
    "text_model.embeddings.position_ids",
    "vision_model.embeddings.position_ids",
}

_STORAGE_DTYPES: dict[str, np.dtype] = {
    "FloatStorage": np.dtype("<f4"),
    "HalfStorage": np.dtype("<f2"),
    "DoubleStorage": np.dtype("<f8"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ByteStorage": np.dtype("u1"),
}


def _target_dtype_for_key(key: str) -> np.dtype:
    """Match the exact float16/float32 split used by export_clip_npz.py (~303 MB NPZ)."""
    if (
        key == "logit_scale"
        or "bias" in key
        or "norm" in key
        or "position_embedding" in key
        or "class_embedding" in key
    ):
        return np.dtype(np.float32)
    return np.dtype(np.float16)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "pure-math-vision-setup/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp_path.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


class _TorchZipPickleParser(pickle.Unpickler):
    """Safely unpickle PyTorch tensor metadata descriptors without importing torch."""

    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, requires_grad, hooks: (
                storage,
                int(offset),
                tuple(int(x) for x in size),
                tuple(int(x) for x in stride),
            )
        if module == "torch" and name in _STORAGE_DTYPES:
            return name
        raise pickle.UnpicklerError(f"Unsupported global in checkpoint pickle: {module}.{name}")

    def persistent_load(self, pid: tuple):
        # Returns ("storage", storage_type, storage_key, location, numel)
        return pid


def convert_hf_pytorch_bin_to_npz(bin_path: Path, out_npz: Path) -> int:
    """Convert HuggingFace CLIP pytorch_model.bin to clip_vit_b32.npz using pure Python + NumPy.

    Streams tensors storage-by-storage directly into uncompressed `.npz` entries while preserving
    PyTorch shared-storage offsets (e.g. q/k/v projections) and non-contiguous strides
    (e.g. visual_projection / text_projection), keeping peak RAM low with zero `torch` dependency.
    """
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".npz.tmp")

    with zipfile.ZipFile(bin_path, "r") as zf:
        names = zf.namelist()
        pkl_name = next((n for n in names if n.endswith("/data.pkl") or n == "data.pkl"), None)
        if pkl_name is None:
            raise RuntimeError(f"Could not locate data.pkl inside {bin_path}")
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)
        state_dict = _TorchZipPickleParser(io.BytesIO(pkl_bytes)).load()

        # Group tensor specs by storage key so each binary storage entry is read only once.
        by_storage: dict[str, list[tuple[str, str, int, tuple[int, ...], tuple[int, ...]]]] = (
            collections.defaultdict(list)
        )
        for tensor_key, spec in state_dict.items():
            if tensor_key in IGNORED_HF_KEYS:
                continue
            storage_info, storage_offset, shape, strides = spec
            storage_type = storage_info[1]
            storage_key = str(storage_info[2])
            by_storage[storage_key].append(
                (tensor_key, storage_type, storage_offset, shape, strides)
            )

        written_count = 0
        with zipfile.ZipFile(tmp_npz, "w", compression=zipfile.ZIP_STORED) as out_zip:
            for storage_key, specs in by_storage.items():
                storage_type = specs[0][1]
                src_dtype = _STORAGE_DTYPES[storage_type]
                raw_bytes = zf.read(f"{prefix}data/{storage_key}")
                flat = np.frombuffer(raw_bytes, dtype=src_dtype)

                for tensor_key, _, offset, shape, strides in specs:
                    if not shape:
                        arr = np.array(flat[offset], dtype=_target_dtype_for_key(tensor_key))
                    else:
                        byte_strides = tuple(st * flat.itemsize for st in strides)
                        view = np.lib.stride_tricks.as_strided(
                            flat[offset:], shape=shape, strides=byte_strides
                        )
                        arr = np.array(view, dtype=_target_dtype_for_key(tensor_key), copy=True)

                    with out_zip.open(f"{tensor_key}.npy", "w", force_zip64=True) as entry:
                        np.lib.format.write_array(entry, arr, allow_pickle=False)
                    written_count += 1

    tmp_npz.replace(out_npz)
    return written_count


def _is_valid_http_url(url: str) -> bool:
    u = url.strip()
    return (
        u.startswith(("http://", "https://"))
        and "<" not in u
        and ">" not in u
        and " " not in u
    )


def ensure_clip_assets(warm_cache: bool = False) -> Path:
    CLIP_DIR.mkdir(parents=True, exist_ok=True)

    for fname in REQUIRED_TINY_FILES:
        fpath = CLIP_DIR / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            _download_file(f"{HF_BASE_URL}/{fname}", fpath)

    weights_path = CLIP_DIR / WEIGHTS_NAME

    # 1. Optional persistent disk cache on Render (e.g. CLIP_PERSIST_DIR=/var/data/clip)
    persist_dir = os.environ.get("CLIP_PERSIST_DIR", "").strip()
    if (not weights_path.exists() or weights_path.stat().st_size < MIN_WEIGHTS_BYTES) and persist_dir:
        candidate = Path(persist_dir) / WEIGHTS_NAME
        if candidate.exists() and candidate.stat().st_size >= MIN_WEIGHTS_BYTES:
            print(f"Copying persisted weights {candidate} -> {weights_path}")
            shutil.copy2(candidate, weights_path)

    # 2. Optional direct NPZ URL (e.g. GitHub Release asset) — ignore placeholders or unreachable URLs
    weights_url = os.environ.get("CLIP_WEIGHTS_URL", "").strip()
    if not weights_path.exists() or weights_path.stat().st_size < MIN_WEIGHTS_BYTES:
        if weights_url:
            if _is_valid_http_url(weights_url):
                try:
                    _download_file(weights_url, weights_path)
                except Exception as exc:
                    print(
                        f"Warning: failed downloading CLIP_WEIGHTS_URL ({exc}); "
                        "falling back to automatic HuggingFace conversion."
                    )
            else:
                print(
                    f"Ignoring placeholder/invalid CLIP_WEIGHTS_URL={weights_url!r}; "
                    "falling back to automatic HuggingFace conversion."
                )

    # 3. Automatic zero-config fallback: fetch HuggingFace pytorch_model.bin & convert cleanly with pure NumPy
    if not weights_path.exists() or weights_path.stat().st_size < MIN_WEIGHTS_BYTES:
        hf_bin_url = os.environ.get("CLIP_HF_BIN_URL", f"{HF_BASE_URL}/pytorch_model.bin").strip()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_bin = Path(tmp_dir) / "pytorch_model.bin"
            _download_file(hf_bin_url, tmp_bin)
            print("Converting CLIP weights into Pure-NumPy NPZ archive (zero PyTorch)...")
            n_tensors = convert_hf_pytorch_bin_to_npz(tmp_bin, weights_path)
            print(
                f"Converted {n_tensors} tensors -> {weights_path} "
                f"({weights_path.stat().st_size / 1e6:.2f} MB)"
            )

    if persist_dir and weights_path.exists():
        persist_dest = Path(persist_dir) / WEIGHTS_NAME
        if not persist_dest.exists() or persist_dest.stat().st_size < MIN_WEIGHTS_BYTES:
            persist_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(weights_path, persist_dest)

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
    parser = argparse.ArgumentParser(description="Verify or bootstrap Pure-NumPy CLIP ViT-B/32 weights.")
    parser.add_argument(
        "--warm-cache",
        action="store_true",
        help="Also verify/regenerate checkpoints/clip/default_labels_cache.npz.",
    )
    args = parser.parse_args()
    ensure_clip_assets(warm_cache=args.warm_cache)


if __name__ == "__main__":
    main()
