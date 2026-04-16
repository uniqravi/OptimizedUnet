#!/usr/bin/env python
"""
Verification script to check if expert ROI recommendations are implemented.

Usage:
    python scripts/verify_roi_settings.py
"""

import re
from pathlib import Path
from typing import Tuple, Dict, Optional


def extract_patch_size(file_path: Path) -> Optional[Tuple[int, int, int]]:
    """Extract patch_size from Python file."""
    content = file_path.read_text()

    # Look for patch_size=(...)
    match = re.search(r'patch_size\s*=\s*\((\d+),\s*(\d+),\s*(\d+)\)', content)
    if match:
        return tuple(map(int, match.groups()))

    return None


def extract_roi_settings(file_path: Path) -> Dict:
    """Extract ROI settings from Python file."""
    content = file_path.read_text()
    settings = {}

    # Extract roi_margin
    match = re.search(r'roi_margin\s*=\s*\((\d+),\s*(\d+),\s*(\d+)\)', content)
    if match:
        settings['roi_margin'] = tuple(map(int, match.groups()))

    # Extract min_roi_size
    match = re.search(r'min_roi_size\s*=\s*\((\d+),\s*(\d+),\s*(\d+)\)', content)
    if match:
        settings['min_roi_size'] = tuple(map(int, match.groups()))

    # Extract patch_size
    patch = extract_patch_size(file_path)
    if patch:
        settings['patch_size'] = patch

    # Extract pos:neg ratio
    match = re.search(r'pos\s*=\s*(\d+)', content)
    if match:
        settings['pos'] = int(match.group(1))

    match = re.search(r'neg\s*=\s*(\d+)', content)
    if match:
        settings['neg'] = int(match.group(1))

    return settings


def check_divisible_by_16(size: Tuple[int, int, int]) -> bool:
    """Check if all dimensions are divisible by 16."""
    return all(s % 16 == 0 for s in size)


def main():
    print("\n" + "="*80)
    print(" ROI SETTINGS VERIFICATION")
    print("="*80)

    # Expected values (Balanced preset)
    expected = {
        'phase1': {
            'patch_size': (64, 128, 192),
        },
        'phase2': {
            'patch_size': (48, 112, 112),
            'roi_margin': (4, 12, 12),
            'min_roi_size': (40, 96, 96),
            'pos': 6,
            'neg': 1,
        }
    }

    project_root = Path(__file__).parent.parent

    # Check files
    files_to_check = {
        'Phase 1 Organ (train_phase1_organ.py)': project_root / 'examples' / 'train_phase1_organ.py',
        'Phase 1 Organ (run_organ_training.py)': project_root / 'examples' / 'run_organ_training.py',
        'Phase 2 Lesion (train_phase2_lesion_roi.py)': project_root / 'examples' / 'train_phase2_lesion_roi.py',
        'Phase 2 Lesion (run_lesion_training.py)': project_root / 'examples' / 'run_lesion_training.py',
        'Lesion Loader (build_lesion_loaders.py)': project_root / 'src' / 'training' / 'organ_lesion_training' / 'build_lesion_loaders.py',
    }

    all_good = True

    print("\n" + "-"*80)
    print(" PHASE 1: ORGAN DETECTION")
    print("-"*80)

    for name, file_path in list(files_to_check.items())[:2]:  # First 2 are Phase 1
        if not file_path.exists():
            print(f"\n❌ {name}")
            print(f"   File not found: {file_path}")
            all_good = False
            continue

        print(f"\n📄 {name}")
        settings = extract_roi_settings(file_path)

        if 'patch_size' in settings:
            actual = settings['patch_size']
            expected_val = expected['phase1']['patch_size']

            if actual == expected_val:
                div16 = "✓" if check_divisible_by_16(actual) else "✗ Not divisible by 16!"
                print(f"   ✓ patch_size = {actual} {div16}")
            else:
                print(f"   ❌ patch_size = {actual}")
                print(f"      Expected: {expected_val}")
                print(f"      → Update to {expected_val} (95th percentile, GPU-optimized)")
                all_good = False
        else:
            print(f"   ⚠  patch_size not found (check manually)")

    print("\n" + "-"*80)
    print(" PHASE 2: LESION DETECTION")
    print("-"*80)

    for name, file_path in list(files_to_check.items())[2:]:  # Remaining are Phase 2
        if not file_path.exists():
            print(f"\n❌ {name}")
            print(f"   File not found: {file_path}")
            all_good = False
            continue

        print(f"\n📄 {name}")
        settings = extract_roi_settings(file_path)

        # Check patch_size
        if 'patch_size' in settings:
            actual = settings['patch_size']
            expected_val = expected['phase2']['patch_size']

            if actual == expected_val:
                div16 = "✓" if check_divisible_by_16(actual) else "✗ Not divisible by 16!"
                print(f"   ✓ patch_size = {actual} {div16}")
            else:
                print(f"   ❌ patch_size = {actual}")
                print(f"      Expected: {expected_val}")
                print(f"      → Update to {expected_val} (lesion-optimized)")
                all_good = False
        else:
            print(f"   ⚠  patch_size not found")

        # Check roi_margin
        if 'roi_margin' in settings:
            actual = settings['roi_margin']
            expected_val = expected['phase2']['roi_margin']

            if actual == expected_val:
                print(f"   ✓ roi_margin = {actual}")
            else:
                print(f"   ❌ roi_margin = {actual}")
                print(f"      Expected: {expected_val}")
                print(f"      → Update to {expected_val} (tight margin: 8mm, 12mm, 12mm)")
                all_good = False
        else:
            if 'lesion' in name.lower():
                print(f"   ⚠  roi_margin not found (check manually)")

        # Check min_roi_size
        if 'min_roi_size' in settings:
            actual = settings['min_roi_size']
            expected_val = expected['phase2']['min_roi_size']

            if actual == expected_val:
                print(f"   ✓ min_roi_size = {actual}")
            else:
                print(f"   ❌ min_roi_size = {actual}")
                print(f"      Expected: {expected_val}")
                print(f"      → Update to {expected_val} (balanced coverage)")
                all_good = False
        else:
            if 'lesion' in name.lower():
                print(f"   ⚠  min_roi_size not found (check manually)")

        # Check pos:neg ratio (only for build_lesion_loaders.py)
        if 'build_lesion_loaders' in str(file_path):
            if 'pos' in settings and 'neg' in settings:
                actual_pos = settings['pos']
                actual_neg = settings['neg']
                expected_pos = expected['phase2']['pos']
                expected_neg = expected['phase2']['neg']

                if actual_pos == expected_pos and actual_neg == expected_neg:
                    print(f"   ✓ pos:neg ratio = {actual_pos}:{actual_neg}")
                else:
                    print(f"   ❌ pos:neg ratio = {actual_pos}:{actual_neg}")
                    print(f"      Expected: {expected_pos}:{expected_neg}")
                    print(f"      → Update to {expected_pos}:{expected_neg} (6:1 for rare lesions)")
                    all_good = False
            else:
                print(f"   ⚠  pos:neg ratio not found (check manually)")

    print("\n" + "="*80)
    if all_good:
        print(" ✓ ALL SETTINGS CORRECT!")
        print("="*80)
        print("\nYour implementation matches the expert recommendations.")
        print("Proceed with training!")
    else:
        print(" ❌ SOME SETTINGS NEED UPDATES")
        print("="*80)
        print("\nReview the recommendations above and update the files accordingly.")
        print("\nSee docs/IMPLEMENTATION_CHANGES.md for detailed instructions.")
        print("\nPreset Options:")
        print("  • Balanced (recommended): See recommendations above")
        print("  • Conservative VRAM: Use smaller patch sizes")
        print("  • Max Context: Use larger patch sizes (requires >40GB GPU)")

    print("\n" + "="*80)
    print(" QUICK REFERENCE: BALANCED PRESET")
    print("="*80)

    print("\nPhase 1 (Organ Detection):")
    print("  patch_size = (64, 128, 192)")
    print("  batch_size = 2")
    print("  num_samples = 4")

    print("\nPhase 2 (Lesion Detection):")
    print("  patch_size = (48, 112, 112)")
    print("  roi_margin = (4, 12, 12)")
    print("  min_roi_size = (40, 96, 96)")
    print("  batch_size = 2")
    print("  num_samples = 6")
    print("  pos:neg = 6:1")

    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
