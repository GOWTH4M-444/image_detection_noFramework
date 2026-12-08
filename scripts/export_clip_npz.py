"""One-time utility to convert OpenAI CLIP ViT-B/32 TorchScript archive into pure-NumPy NPZ."""

from pathlib import Path
import numpy as np
import torch


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "checkpoints" / "clip"
    pt_file = out_dir / "ViT-B-32.pt"
    if not pt_file.exists():
        raise FileNotFoundError(f"Missing {pt_file}")

    jit_m = torch.jit.load(str(pt_file), map_location="cpu").eval()
    sd = jit_m.state_dict()

    mapped: dict[str, np.ndarray] = {}
    mapped["logit_scale"] = sd["logit_scale"].cpu().numpy().astype(np.float32)

    # Vision Transformer
    mapped["vision_model.embeddings.class_embedding"] = sd["visual.class_embedding"].cpu().numpy().astype(np.float32)
    mapped["vision_model.embeddings.patch_embedding.weight"] = sd["visual.conv1.weight"].cpu().numpy().astype(np.float16)
    mapped["vision_model.embeddings.position_embedding.weight"] = sd["visual.positional_embedding"].cpu().numpy().astype(np.float32)
    mapped["vision_model.pre_layrnorm.weight"] = sd["visual.ln_pre.weight"].cpu().numpy().astype(np.float32)
    mapped["vision_model.pre_layrnorm.bias"] = sd["visual.ln_pre.bias"].cpu().numpy().astype(np.float32)
    mapped["vision_model.post_layernorm.weight"] = sd["visual.ln_post.weight"].cpu().numpy().astype(np.float32)
    mapped["vision_model.post_layernorm.bias"] = sd["visual.ln_post.bias"].cpu().numpy().astype(np.float32)
    mapped["visual_projection.weight"] = sd["visual.proj"].cpu().numpy().T.astype(np.float16)

    for i in range(12):
        op = f"visual.transformer.resblocks.{i}"
        hp = f"vision_model.encoder.layers.{i}"
        mapped[f"{hp}.layer_norm1.weight"] = sd[f"{op}.ln_1.weight"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.layer_norm1.bias"] = sd[f"{op}.ln_1.bias"].cpu().numpy().astype(np.float32)
        qw, kw, vw = np.split(sd[f"{op}.attn.in_proj_weight"].cpu().numpy(), 3, axis=0)
        qb, kb, vb = np.split(sd[f"{op}.attn.in_proj_bias"].cpu().numpy(), 3, axis=0)
        mapped[f"{hp}.self_attn.q_proj.weight"] = qw.astype(np.float16)
        mapped[f"{hp}.self_attn.k_proj.weight"] = kw.astype(np.float16)
        mapped[f"{hp}.self_attn.v_proj.weight"] = vw.astype(np.float16)
        mapped[f"{hp}.self_attn.q_proj.bias"] = qb.astype(np.float32)
        mapped[f"{hp}.self_attn.k_proj.bias"] = kb.astype(np.float32)
        mapped[f"{hp}.self_attn.v_proj.bias"] = vb.astype(np.float32)
        mapped[f"{hp}.self_attn.out_proj.weight"] = sd[f"{op}.attn.out_proj.weight"].cpu().numpy().astype(np.float16)
        mapped[f"{hp}.self_attn.out_proj.bias"] = sd[f"{op}.attn.out_proj.bias"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.layer_norm2.weight"] = sd[f"{op}.ln_2.weight"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.layer_norm2.bias"] = sd[f"{op}.ln_2.bias"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.mlp.fc1.weight"] = sd[f"{op}.mlp.c_fc.weight"].cpu().numpy().astype(np.float16)
        mapped[f"{hp}.mlp.fc1.bias"] = sd[f"{op}.mlp.c_fc.bias"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.mlp.fc2.weight"] = sd[f"{op}.mlp.c_proj.weight"].cpu().numpy().astype(np.float16)
        mapped[f"{hp}.mlp.fc2.bias"] = sd[f"{op}.mlp.c_proj.bias"].cpu().numpy().astype(np.float32)

    # Text Transformer
    mapped["text_model.embeddings.token_embedding.weight"] = sd["token_embedding.weight"].cpu().numpy().astype(np.float16)
    mapped["text_model.embeddings.position_embedding.weight"] = sd["positional_embedding"].cpu().numpy().astype(np.float32)
    mapped["text_model.final_layer_norm.weight"] = sd["ln_final.weight"].cpu().numpy().astype(np.float32)
    mapped["text_model.final_layer_norm.bias"] = sd["ln_final.bias"].cpu().numpy().astype(np.float32)
    mapped["text_projection.weight"] = sd["text_projection"].cpu().numpy().T.astype(np.float16)

    for i in range(12):
        op = f"transformer.resblocks.{i}"
        hp = f"text_model.encoder.layers.{i}"
        mapped[f"{hp}.layer_norm1.weight"] = sd[f"{op}.ln_1.weight"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.layer_norm1.bias"] = sd[f"{op}.ln_1.bias"].cpu().numpy().astype(np.float32)
        qw, kw, vw = np.split(sd[f"{op}.attn.in_proj_weight"].cpu().numpy(), 3, axis=0)
        qb, kb, vb = np.split(sd[f"{op}.attn.in_proj_bias"].cpu().numpy(), 3, axis=0)
        mapped[f"{hp}.self_attn.q_proj.weight"] = qw.astype(np.float16)
        mapped[f"{hp}.self_attn.k_proj.weight"] = kw.astype(np.float16)
        mapped[f"{hp}.self_attn.v_proj.weight"] = vw.astype(np.float16)
        mapped[f"{hp}.self_attn.q_proj.bias"] = qb.astype(np.float32)
        mapped[f"{hp}.self_attn.k_proj.bias"] = kb.astype(np.float32)
        mapped[f"{hp}.self_attn.v_proj.bias"] = vb.astype(np.float32)
        mapped[f"{hp}.self_attn.out_proj.weight"] = sd[f"{op}.attn.out_proj.weight"].cpu().numpy().astype(np.float16)
        mapped[f"{hp}.self_attn.out_proj.bias"] = sd[f"{op}.attn.out_proj.bias"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.layer_norm2.weight"] = sd[f"{op}.ln_2.weight"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.layer_norm2.bias"] = sd[f"{op}.ln_2.bias"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.mlp.fc1.weight"] = sd[f"{op}.mlp.c_fc.weight"].cpu().numpy().astype(np.float16)
        mapped[f"{hp}.mlp.fc1.bias"] = sd[f"{op}.mlp.c_fc.bias"].cpu().numpy().astype(np.float32)
        mapped[f"{hp}.mlp.fc2.weight"] = sd[f"{op}.mlp.c_proj.weight"].cpu().numpy().astype(np.float16)
        mapped[f"{hp}.mlp.fc2.bias"] = sd[f"{op}.mlp.c_proj.bias"].cpu().numpy().astype(np.float32)

    npz_path = out_dir / "clip_vit_b32.npz"
    np.savez(npz_path, **mapped)
    pt_file.unlink(missing_ok=True)
    print(f"Exported {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB, {len(mapped)} arrays)")


if __name__ == "__main__":
    main()
