"""
One-time checkpoint converter: remap keys for BatchNorm architecture changes.

Changes handled:
  1. head: Conv3d → Sequential(BN, Conv3d)
     - head.weight → head.1.weight
     - head.bias   → head.1.bias
  2. AttentionGate3D: self.bn removed, self.bn_enc/bn_dec added
     - skip_fusion_modules.*.gate.bn.* → dropped (new bn_enc/bn_dec init fresh)

Usage:
    python scripts/convert_checkpoint_add_bn.py /path/to/old.pth /path/to/converted.pth
"""
import sys
import torch


def convert(src_path: str, dst_path: str):
    ckpt = torch.load(src_path, map_location="cpu")
    old_sd = ckpt["model_state_dict"]
    new_sd = {}
    dropped = []
    remapped = []

    for key, val in old_sd.items():
        # 1. Head: bare Conv3d → Sequential(BN, Conv3d)
        if key == "head.weight":
            new_key = "head.1.weight"
            new_sd[new_key] = val
            remapped.append(f"{key} → {new_key}")
        elif key == "head.bias":
            new_key = "head.1.bias"
            new_sd[new_key] = val
            remapped.append(f"{key} → {new_key}")

        # 2. AttentionGate3D: old post-addition self.bn → removed
        elif ".gate.bn." in key:
            dropped.append(key)

        # 3. Everything else: keep as-is
        else:
            new_sd[key] = val

    ckpt["model_state_dict"] = new_sd
    torch.save(ckpt, dst_path)

    print(f"Checkpoint converted: {src_path} → {dst_path}")
    print(f"  Epoch: {ckpt.get('epoch', '?')}, Best Dice: {ckpt.get('best_metric', '?'):.4f}")
    print(f"\nRemapped keys ({len(remapped)}):")
    for r in remapped:
        print(f"  {r}")
    print(f"\nDropped keys ({len(dropped)}):")
    for d in dropped:
        print(f"  {d}")
    print(f"\nNew BN layers (will init fresh on load with strict=False):")
    print("  head.0.* (BatchNorm3d before classification)")
    print("  skip_fusion_modules.*.gate.bn_enc.* (per-branch BN)")
    print("  skip_fusion_modules.*.gate.bn_dec.* (per-branch BN)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <input.pth> <output.pth>")
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2])
