"""
Extract discovered architecture from NAS V2 training.

Based on epoch 80 alphas from run_code_nas_v2.txt (latest results).
"""
import json
from pathlib import Path

# Alphas from Epoch 80 (strongest convergence)
V2_ALPHAS_EPOCH_80 = [
    [0.22480354, 0.65502745, 0.12016898],  # Encoder Stage 0 → GELAN (65.5%)
    [0.39846894, 0.3439372,  0.2575939],   # Encoder Stage 1 → SE (39.8%)
    [0.30182067, 0.3862126,  0.3119667],   # Encoder Stage 2 → GELAN (38.6%)
    [0.20026772, 0.2457386,  0.55399376],  # Bottleneck → DepthChannelSE (55.4%)
    [0.18386564, 0.4164946,  0.39963976],  # Decoder Fusion 0 → GELAN (41.6%)
    [0.4276424,  0.24014817, 0.33220938],  # Decoder Fusion 1 → SE (42.8%)
    [0.53768635, 0.07028028, 0.39203334],  # Decoder Fusion 2 → SE (53.8%)
]

OPERATION_NAMES = ["se", "gelan", "depth_channel_se"]


def extract_architecture():
    """Extract discrete architecture from alphas."""

    # Find winning operation for each stage
    architecture = {
        "encoder": [],
        "bottleneck": None,
        "decoder_upsample": "depthwise_separable",  # Fixed in V2
        "decoder_fusion": [],
    }

    # Encoder stages (0-2)
    for i in range(3):
        alphas = V2_ALPHAS_EPOCH_80[i]
        winner_idx = alphas.index(max(alphas))
        architecture["encoder"].append({
            "stage": i,
            "operation": OPERATION_NAMES[winner_idx],
            "confidence": max(alphas),
            "all_alphas": alphas,
        })

    # Bottleneck (alpha 3)
    alphas = V2_ALPHAS_EPOCH_80[3]
    winner_idx = alphas.index(max(alphas))
    architecture["bottleneck"] = {
        "operation": OPERATION_NAMES[winner_idx],
        "confidence": max(alphas),
        "all_alphas": alphas,
    }

    # Decoder fusion (alphas 4-6)
    for i in range(3):
        alphas = V2_ALPHAS_EPOCH_80[4 + i]
        winner_idx = alphas.index(max(alphas))
        architecture["decoder_fusion"].append({
            "stage": i,
            "operation": OPERATION_NAMES[winner_idx],
            "confidence": max(alphas),
            "all_alphas": alphas,
        })

    return architecture


def print_architecture(arch):
    """Print discovered architecture."""
    print("=" * 80)
    print(" DISCOVERED ARCHITECTURE (V2 - Epoch 80)")
    print("=" * 80)

    print("\nENCODER STAGES:")
    print("-" * 80)
    for stage in arch["encoder"]:
        print(f"  Stage {stage['stage']}: {stage['operation']:<20} "
              f"(confidence: {stage['confidence']:.1%})")
        print(f"    Alphas: {stage['all_alphas']}")

    print("\nBOTTLENECK:")
    print("-" * 80)
    print(f"  Operation: {arch['bottleneck']['operation']:<20} "
          f"(confidence: {arch['bottleneck']['confidence']:.1%})")
    print(f"  Alphas: {arch['bottleneck']['all_alphas']}")

    print("\nDECODER UPSAMPLING:")
    print("-" * 80)
    print(f"  All stages: {arch['decoder_upsample']} (FIXED in V2)")

    print("\nDECODER FUSION:")
    print("-" * 80)
    for stage in arch["decoder_fusion"]:
        print(f"  Stage {stage['stage']}: {stage['operation']:<20} "
              f"(confidence: {stage['confidence']:.1%})")
        print(f"    Alphas: {stage['all_alphas']}")

    print("\n" + "=" * 80)
    print(" ARCHITECTURE SUMMARY")
    print("=" * 80)

    # Count operations
    encoder_ops = [s["operation"] for s in arch["encoder"]]
    decoder_ops = [s["operation"] for s in arch["decoder_fusion"]]
    all_ops = encoder_ops + [arch["bottleneck"]["operation"]] + decoder_ops

    op_counts = {}
    for op in all_ops:
        op_counts[op] = op_counts.get(op, 0) + 1

    print(f"\nOperation usage (7 total stages):")
    for op, count in sorted(op_counts.items(), key=lambda x: -x[1]):
        print(f"  {op}: {count}/7 stages ({count/7:.1%})")

    # Strong convergence
    strong_conv = [s for s in arch["encoder"] + [arch["bottleneck"]] + arch["decoder_fusion"]
                   if s["confidence" if "confidence" in s else "confidence"] > 0.50]
    print(f"\nStrong convergence (>50%): {len(strong_conv)}/7 stages")
    for stage in strong_conv:
        stage_name = f"Encoder {stage['stage']}" if "stage" in stage and stage["stage"] < 3 else \
                     "Bottleneck" if "stage" not in stage else \
                     f"Decoder Fusion {stage['stage']}"
        print(f"  {stage_name}: {stage.get('operation', stage['operation'])} ({stage.get('confidence', stage['confidence']):.1%})")

    print("=" * 80)


def create_genotype(arch):
    """Create simplified genotype for Phase 2."""
    return {
        "name": "V2_Discovered_Epoch80",
        "encoder_channels": [64, 128, 256, 512],
        "encoder_ops": [s["operation"] for s in arch["encoder"]],
        "bottleneck_op": arch["bottleneck"]["operation"],
        "decoder_upsample": arch["decoder_upsample"],
        "decoder_fusion_ops": [s["operation"] for s in arch["decoder_fusion"]],
        "performance": {
            "dice": 0.1782,
            "iou": 0.1006,
            "epoch": 74,
        }
    }


def main():
    """Extract and save architecture."""
    print("\nExtracting V2 architecture from epoch 80 alphas...")

    # Extract architecture
    architecture = extract_architecture()

    # Print summary
    print_architecture(architecture)

    # Create output directory
    output_dir = Path("experiments/nas_search_v2")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save full architecture
    arch_path = output_dir / "discovered_architecture_epoch80.json"
    with open(arch_path, "w") as f:
        json.dump(architecture, f, indent=2)
    print(f"\n✓ Full architecture saved to: {arch_path}")

    # Save genotype for Phase 2
    genotype = create_genotype(architecture)
    genotype_path = output_dir / "genotype_phase2.json"
    with open(genotype_path, "w") as f:
        json.dump(genotype, f, indent=2)
    print(f"✓ Genotype saved to: {genotype_path}")

    print("\n" + "=" * 80)
    print(" READY FOR PHASE 2")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Build discrete U-Net with discovered operations")
    print("  2. Train from scratch on full dataset (no train/val split)")
    print("  3. Use larger patches if memory allows")
    print("  4. Train for 200-300 epochs")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
