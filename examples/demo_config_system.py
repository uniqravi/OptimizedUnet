#!/usr/bin/env python
"""
Demonstration of the YAML config + CLI override system.

This script shows how the configuration priority works:
1. Default values (from UNetTrainingConfig)
2. YAML config (overrides defaults)
3. Command-line args (highest priority, overrides YAML)

Usage:
    # Demo with organ config
    python examples/demo_config_system.py --config configs/organ_config.yaml

    # Demo with overrides
    python examples/demo_config_system.py \
        --config configs/organ_config.yaml \
        --epochs 50 \
        --batch_size 4 \
        --patch_size 32 64 64
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from training.config_utils import create_config_parser, load_config_from_args


def main():
    """Demonstrate config loading and CLI overrides."""

    print("\n" + "="*80)
    print(" YAML CONFIG + CLI OVERRIDE SYSTEM DEMONSTRATION")
    print("="*80)

    # Create parser
    parser = create_config_parser("Config System Demo")
    args = parser.parse_args()

    # Load config
    print("\n--- Loading Configuration ---")
    if args.config:
        print(f"Config file: {args.config}")
    else:
        print("No config file specified (using defaults)")

    config = load_config_from_args(args)

    # Print configuration summary
    print("\n" + "="*80)
    print(" LOADED CONFIGURATION")
    print("="*80)
    config.print_summary()

    # Show priority demonstration
    print("\n" + "="*80)
    print(" CONFIGURATION PRIORITY SYSTEM")
    print("="*80)
    print("\nThe system uses a 3-level priority hierarchy:")
    print("  1. Defaults (from UNetTrainingConfig)")
    print("  2. YAML config (overrides defaults)")
    print("  3. Command-line args (highest priority, overrides YAML)")

    print("\nExample:")
    print("  If YAML has epochs=200 and CLI has --epochs 100")
    print("  Result: epochs=100 (CLI wins)")

    # Show how to use this config
    print("\n" + "="*80)
    print(" USAGE IN TRAINING SCRIPTS")
    print("="*80)
    print("\nThis config object can be used directly in trainers:")
    print("""
from training.organ_lesion_training import OrganTrainer

trainer = OrganTrainer(
    config=config,
    train_loader=train_loader,
    val_loader=val_loader_full,
    val_loader_patches=val_loader_patches,
)

trainer.train()
""")

    print("\n" + "="*80)
    print(" EXAMPLE USAGE PATTERNS")
    print("="*80)

    print("\n1. With YAML config only:")
    print("   python examples/run_organ_training.py --config configs/organ_config.yaml")

    print("\n2. Override specific parameters:")
    print("   python examples/run_organ_training.py \\")
    print("     --config configs/organ_config.yaml \\")
    print("     --epochs 100 \\")
    print("     --batch_size 4 \\")
    print("     --patch_size 64 128 128")

    print("\n3. Without YAML (all from CLI):")
    print("   python examples/run_organ_training.py \\")
    print("     --data_dir /path/to/data \\")
    print("     --epochs 200 \\")
    print("     --batch_size 2")

    print("\n4. Phase 2 with organ checkpoint:")
    print("   python examples/run_lesion_training.py \\")
    print("     --config configs/lesion_config.yaml \\")
    print("     --organ_ckpt /path/to/organ/best.pth \\")
    print("     --p_gt 0.7 \\")
    print("     --epochs 100")

    print("\n" + "="*80)
    print(" DEMO COMPLETE")
    print("="*80)
    print("\nThe configuration system is ready to use!")
    print("See examples/USAGE.md for comprehensive documentation.")
    print("\n")


if __name__ == "__main__":
    main()
