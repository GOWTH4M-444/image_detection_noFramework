"""Train and save the pure-math real-photo MultiTaskVisionModel checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
import time

from data_engine.real_dataset import CustomVisionDataset
from nn_core import MultiTaskVisionModel
from nn_core.trainer import train_minibatch_curriculum


def main() -> None:
    t0 = time.perf_counter()
    print("Loading real 32x32 photo dataset (4,000 train / 800 val across 10 classes)...")
    dataset = CustomVisionDataset(train_per_class=400, val_per_class=80, max_seq_len=16)

    model = MultiTaskVisionModel(
        num_classes=len(dataset.classes),
        vocab_size=len(dataset.vocab),
        fp_dim=128,
        rnn_hidden_dim=64,
        seed=42,
    )
    print(
        f"Initialized pure-math 4-Conv model: {model.parameter_count():,} parameters | "
        f"{len(dataset.classes)} classes | {len(dataset.vocab)} vocab tokens."
    )

    def on_epoch(rec: dict) -> None:
        print(
            f"Epoch {rec['epoch']:2d}/{rec['total_epochs']} ({rec['elapsed_ms']/1000:.1f}s) | "
            f"lr={rec['lr']:.5f} | t_loss={rec['train_loss']:.3f} | v_loss={rec['val_loss']:.3f} | "
            f"v_acc={rec['val_acc']:.3f} | v_iou={rec['val_iou']:.3f} | v_tok={rec['val_tok_acc']:.3f}",
            flush=True,
        )

    history = train_minibatch_curriculum(
        model,
        dataset,
        epochs=22,
        batch_size=32,
        base_lr=0.0025,
        optimizer_name="adam",
        anneal_schedule="cosine",
        box_weight=6.0,
        preview_val_idx=0,
        seed=99,
        augment=True,
        weight_decay=1e-4,
        on_epoch=on_epoch,
    )

    ckpt_dir = Path(__file__).resolve().parent / "checkpoints" / "default_model"
    last = history[-1]
    model.save(
        ckpt_dir,
        extra_meta={
            "classes": dataset.classes,
            "max_seq_len": dataset.max_seq_len,
            "train_per_class": 400,
            "val_per_class": 80,
            "final_metrics": {
                "val_loss": last["val_loss"],
                "val_acc": last["val_acc"],
                "val_iou": last["val_iou"],
                "val_tok_acc": last["val_tok_acc"],
            },
        },
    )
    dataset.vocab.save(ckpt_dir / "vocab.json")
    (ckpt_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    elapsed = time.perf_counter() - t0
    print(f"\nSaved real-photo checkpoint to {ckpt_dir} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
