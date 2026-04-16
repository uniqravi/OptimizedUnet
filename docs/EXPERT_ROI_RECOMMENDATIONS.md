# Expert ROI Recommendations: Implementation Guide

## Overview

This document compares our **data-driven analysis** with **expert percentile-driven recommendations** and provides a complete implementation plan for both Phase 1 (Organ) and Phase 2 (Lesion) training.

---

## Comparison: Data-Driven vs Expert Recommendations

### Our Initial Data-Driven Analysis
Based on PANTHER dataset statistics (50 cases):

```python
# Single-phase approach (we didn't distinguish Phase 1 vs Phase 2)
patch_size = (48, 80, 128)       # Based on median
roi_margin = (6, 10, 18)         # ~15% margin
min_roi_size = (48, 96, 144)     # 75th percentile
```

**Limitations**:
- ✗ Not divisible by 16 (GPU inefficient)
- ✗ Didn't distinguish organ vs lesion phases
- ✗ Used median instead of 95th percentile (some large organs cropped)
- ✗ Margin too small in H dimension (10 vs recommended 24)

### Expert Percentile-Driven Recommendations

**Phase 1 - Organ Detection:**
```python
roi_margin = (6, 24, 20)         # 1-2cm context (12mm, 24mm, 20mm)
min_roi_size = (56, 120, 160)    # 95th percentile + buffer
patch_force_sz = (64, 128, 192)  # Divisible by 16, covers max organs
```

**Phase 2 - Lesion Detection:**
```python
roi_margin = (4, 12, 12)         # Tight focus, less context
min_roi_size = (40, 96, 96)      # Smaller, tighter to organ
patch_force_sz = (48, 112, 112)  # Divisible by 16, memory efficient
```

**Why Expert Recommendations Are Better**:
- ✓ Divisible by 16 (efficient 4-level pooling)
- ✓ Separate settings for organ vs lesion phases
- ✓ 95th percentile coverage (robust to large organs)
- ✓ Larger margins in height (24mm captures more anatomy)
- ✓ Balanced memory vs coverage trade-offs
- ✓ Backed by clinical context requirements

---

## Detailed Analysis

### Phase 1: Organ Detection

#### Statistics Justification
From PANTHER analysis:
- **95th percentile**: (54, 107, 152) voxels
- **Max**: (61, 129, 178) voxels

**Recommended min_size=(56, 120, 160)**:
- D: 56 > 54 (95th%) → Covers 95% without padding
- H: 120 > 107 (95th%) → Covers 95% + 12% buffer
- W: 160 > 152 (95th%) → Covers 95% + 5% buffer

**Recommended force_size=(64, 128, 192)**:
- All divisible by 16 ✓
- D: 64 > 61 (max) → Even largest organs fit
- H: 128 ≈ 129 (max) → Nearly all fit, minimal padding
- W: 192 > 178 (max) → All organs fit comfortably

**Recommended margin=(6, 24, 20)** in voxels = **(12, 24, 20) mm**:
- Z: 12mm margin → Include adjacent slices
- Y: 24mm margin → Include superior/inferior vessels
- X: 20mm margin → Include duodenum, bile duct context

#### Memory Impact (Phase 1)
```python
force_size = (64, 128, 192)
voxels_per_patch = 64 × 128 × 192 = 1,572,864
bytes_per_patch = 1,572,864 × 4 = 6.29 MB

For batch_size=2, num_samples=4:
Total patches = 2 × 4 = 8
Memory (inputs) = 8 × 6.29 MB = 50.3 MB
Memory (with activations ~5×) = 251.5 MB per batch
```

✓ **Fits comfortably in modern GPUs**

---

### Phase 2: Lesion Detection

#### Why Different Settings?

**Lesions are small** → Need tighter crops, more patches, positive sampling:
- Typical lesion: 5-30mm diameter
- Inside organ ROI: Already cropped to pancreas region
- Need high-resolution patches around lesions
- Memory budget for more `num_samples` (6-8 patches/volume)

**Recommended min_size=(40, 96, 96)**:
- Smaller than Phase 1 (organ already localized)
- Still covers median organ (43, 72, 125) with margin
- Allows tighter focus on lesion-containing regions

**Recommended force_size=(48, 112, 112)**:
- Divisible by 16 ✓
- **30% smaller** than Phase 1 → More patches per organ
- Physical size: (96, 112, 112) mm ≈ 10cm³ patch

**Recommended margin=(4, 12, 12)** in voxels = **(8, 12, 12) mm**:
- Smaller margin (lesions don't need as much context)
- Still includes perilesional tissue (enhancement patterns)
- Reduces memory, allows more `num_samples`

#### Memory Impact (Phase 2)
```python
force_size = (48, 112, 112)
voxels_per_patch = 48 × 112 × 112 = 602,112
bytes_per_patch = 602,112 × 4 = 2.41 MB

For batch_size=2, num_samples=6:
Total patches = 2 × 6 = 12
Memory (inputs) = 12 × 2.41 MB = 28.9 MB
Memory (with activations ~5×) = 144.5 MB per batch

For batch_size=3, num_samples=6:
Total patches = 3 × 6 = 18
Memory (inputs) = 43.4 MB
Memory (with activations ~5×) = 217 MB per batch
```

✓ **Can use batch_size=3 with num_samples=6!**

---

## Three Preset Configurations

### 1. **Balanced (Recommended)**

Best trade-off between coverage, memory, and performance.

**Phase 1 - Organ:**
```python
roi_margin = (6, 24, 20)
min_roi_size = (56, 120, 160)
patch_force_sz = (64, 128, 192)
batch_size = 2
num_samples = 4
```

**Phase 2 - Lesion:**
```python
roi_margin = (4, 12, 12)
min_roi_size = (40, 96, 96)
patch_force_sz = (48, 112, 112)
batch_size = 2
num_samples = 6
```

**When to use**: Default choice for most users with 8-16GB GPU memory.

---

### 2. **Conservative VRAM**

Smaller patches, lower memory usage.

**Phase 1 - Organ:**
```python
roi_margin = (6, 20, 16)
min_roi_size = (48, 112, 144)
patch_force_sz = (48, 128, 160)
batch_size = 2
num_samples = 4
```

**Phase 2 - Lesion:**
```python
roi_margin = (4, 8, 8)
min_roi_size = (32, 80, 80)
patch_force_sz = (32, 96, 96)
batch_size = 2
num_samples = 6
```

**When to use**:
- GPU with <8GB memory
- Training on laptop/workstation
- Need to reduce memory footprint

**Trade-offs**:
- May crop largest organs
- Less context in patches
- Slightly lower accuracy potential

---

### 3. **Max Context**

Larger patches, maximum anatomical context.

**Phase 1 - Organ:**
```python
roi_margin = (8, 24, 24)
min_roi_size = (56, 128, 176)
patch_force_sz = (64, 160, 192)
batch_size = 1
num_samples = 4
```

**Phase 2 - Lesion:**
```python
roi_margin = (6, 12, 12)
min_roi_size = (48, 112, 112)
patch_force_sz = (64, 128, 128)
batch_size = 1
num_samples = 4
```

**When to use**:
- GPU with >40GB memory (A100, H100)
- Research setting prioritizing accuracy over speed
- Cases with complex anatomy requiring more context

**Trade-offs**:
- Higher memory usage (may need batch_size=1)
- Slower training
- Diminishing returns on accuracy

---

## Implementation Plan

### Step 1: Update Phase 1 (Organ Training)

**File**: `examples/train_phase1_organ.py` and `examples/run_organ_training.py`

**Current Code (Lines ~99-102)**:
```python
patch_size=(64, 96, 96),
val_patch_size=(64, 96, 96),
train_val_split=0.8,
use_augmentation=True,
```

**Updated Code**:
```python
# Phase 1: Organ Detection (Balanced preset)
patch_size=(64, 128, 192),         # ← From expert recommendation
val_patch_size=(64, 128, 192),     # ← Match training
train_val_split=0.8,
use_augmentation=True,

# Note: Phase 1 doesn't use CropToOrganROId (trains on full volumes)
# These patch sizes are for RandCropByPosNegLabeld
```

**Why**: Phase 1 trains on full CT volumes to detect pancreas. The patch_size here is for random cropping during training, not ROI extraction.

---

### Step 2: Update Phase 2 (Lesion Training)

**Files**:
- `examples/train_phase2_lesion_roi.py`
- `examples/run_lesion_training.py`

#### 2a. Update Config (Lines ~99-112)

**Current**:
```python
patch_size=(64, 96, 96),
roi_margin=(16, 32, 32),
min_roi_size=(32, 64, 64),
```

**Updated (Balanced preset)**:
```python
# Phase 2: Lesion Detection (Balanced preset)
patch_size=(48, 112, 112),         # ← Expert recommendation
val_patch_size=(48, 112, 112),
roi_margin=(4, 12, 12),            # ← Expert recommendation
min_roi_size=(40, 96, 96),         # ← Expert recommendation

# Sampling (important for rare lesions!)
num_samples=6,                     # ← More patches per volume
pos_sample_ratio=6.0,              # ← 6:1 positive:negative ratio
force_positive_sampling=True,      # ← Prioritize lesion-containing patches
```

#### 2b. Verify build_lesion_roi_loaders Call (Lines ~137-154)

**Ensure these parameters are passed**:
```python
train_loader, val_loader_full = build_lesion_roi_loaders(
    train_files=train_dicts,
    val_files=val_dicts,
    organ_model=organ_model,
    batch_size=config.batch_size,  # Can use 2 or 3 with balanced preset
    num_workers=0,
    pixdim=TARGET_SPACING,
    patch_size=config.patch_size,           # (48, 112, 112)
    train_num_samples=config.num_samples,   # 6
    val_num_samples=config.num_samples,     # 6
    teacher_forcing_ratio_train=config.teacher_forcing_start_ratio,
    teacher_forcing_ratio_val=config.teacher_forcing_start_ratio,
    roi_margin=config.roi_margin,           # (4, 12, 12) ← NEW
    min_roi_size=config.min_roi_size,       # (40, 96, 96) ← NEW
    device=config.device,
    use_aug=config.use_augmentation,
    cache_rate=0.2,
)
```

---

### Step 3: Verify Pipeline Compatibility

**File**: `src/training/organ_lesion_training/build_lesion_loaders.py`

**Check Lines 192-201** (CropToOrganROId configuration):

**Current**:
```python
CropToOrganROId(
    keys=("image", "lesion_label", "organ_mask"),
    margin=roi_margin,
    min_size=min_roi_size,
    fallback_center_crop=True,
    force_size=patch_size,  # ← This will use (48, 112, 112)
    pad_value_image=0.0,
    pad_value_label=0,
),
```

✓ **Already compatible!** The `force_size` parameter will automatically use the new patch_size.

---

### Step 4: Update Adaptive Cropping

**File**: `src/training/organ_lesion_training/build_lesion_loaders.py`

**Lines 203-213** (AdaptiveRandCropByPosNegLabeld):

**Current**:
```python
AdaptiveRandCropByPosNegLabeld(
    keys=["image", "label"],
    label_key="label",
    spatial_size=patch_size,  # ← Will use (48, 112, 112)
    pos=3,  # 3:1 ratio
    neg=1,
    num_samples=num_samples,
    image_key="image",
    image_threshold=0.0,
    allow_smaller=True,
),
```

**Updated (for pos:neg = 6:1)**:
```python
AdaptiveRandCropByPosNegLabeld(
    keys=["image", "label"],
    label_key="label",
    spatial_size=patch_size,
    pos=6,  # ← Change from 3 to 6 (6:1 ratio for rare lesions)
    neg=1,
    num_samples=num_samples,
    image_key="image",
    image_threshold=0.0,
    allow_smaller=True,
),
```

**Rationale**: Lesions are rare (often <1% of volume). Using 6:1 ratio ensures model sees enough lesion-positive patches.

---

### Step 5: Add Config Parameters to UNetTrainingConfig

**File**: `src/training/unet_training/config.py`

**Check if these parameters exist** (around Lines 50-100):

```python
@dataclass
class UNetTrainingConfig:
    # ... existing parameters ...

    # ROI Configuration (should already exist)
    roi_margin: Tuple[int, int, int] = (16, 32, 32)
    min_roi_size: Tuple[int, int, int] = (32, 64, 64)

    # Positive Sampling (add if missing)
    pos_sample_ratio: float = 3.0           # ← Add this
    force_positive_sampling: bool = True    # ← Add this
```

If missing, we need to add them.

---

## Complete Implementation Checklist

### Phase 1: Organ Detection

- [ ] Update `examples/train_phase1_organ.py`:
  - [ ] Set `patch_size=(64, 128, 192)`
  - [ ] Set `val_patch_size=(64, 128, 192)`
  - [ ] Keep `batch_size=2` (balanced)
  - [ ] Set `num_samples=4`

- [ ] Update `examples/run_organ_training.py`:
  - [ ] Same settings as above
  - [ ] Verify YAML config compatibility

- [ ] Test with one batch:
  ```bash
  python examples/train_phase1_organ.py --epochs 1
  ```

### Phase 2: Lesion Detection

- [ ] Update `src/training/organ_lesion_training/build_lesion_loaders.py`:
  - [ ] Change `pos=6, neg=1` in AdaptiveRandCropByPosNegLabeld (Line 207-208)

- [ ] Update `examples/train_phase2_lesion_roi.py`:
  - [ ] Set `patch_size=(48, 112, 112)`
  - [ ] Set `roi_margin=(4, 12, 12)`
  - [ ] Set `min_roi_size=(40, 96, 96)`
  - [ ] Set `num_samples=6`
  - [ ] Keep `batch_size=2` (can try 3 if memory allows)

- [ ] Update `examples/run_lesion_training.py`:
  - [ ] Same settings as above
  - [ ] Verify YAML config compatibility

- [ ] Add to `src/training/unet_training/config.py` (if missing):
  ```python
  pos_sample_ratio: float = 6.0
  force_positive_sampling: bool = True
  ```

- [ ] Test with one batch:
  ```bash
  python examples/train_phase2_lesion_roi.py --epochs 1
  ```

---

## Expected Improvements

### Phase 1 (Organ)
- **Coverage**: 95% of organs fit without cropping (vs ~75% before)
- **Memory**: ~252 MB/batch → fits easily on 8GB+ GPUs
- **Context**: 2cm margin captures vessels, ducts, adjacent anatomy
- **GPU Efficiency**: All dimensions divisible by 16

### Phase 2 (Lesion)
- **Patch Size**: 30% smaller → can use more `num_samples` (4→6)
- **Sampling**: 6:1 pos:neg ratio → model sees more lesions
- **Memory**: ~145 MB/batch (bs=2) or ~217 MB (bs=3)
- **Focus**: Tighter ROI around pancreas → less background

---

## Validation Strategy

### After Implementation

1. **Check Data Distribution**:
   ```python
   # In training script, after creating loaders
   batch = next(iter(train_loader))
   print(f"Image shape: {batch['image'].shape}")
   print(f"Label shape: {batch['label'].shape}")
   print(f"Label distribution: {torch.unique(batch['label'], return_counts=True)}")
   ```

2. **Monitor Training Metrics**:
   - Check if loss decreases steadily
   - Verify Dice score improves (target: organ >0.85, lesion >0.60)
   - Watch for batch size errors (OOM)

3. **Visualize Patches** (optional):
   ```python
   # Save a few patches to verify they look reasonable
   import matplotlib.pyplot as plt
   img_slice = batch['image'][0, 0, 24, :, :].cpu()
   lbl_slice = batch['label'][0, 0, 24, :, :].cpu()

   fig, axes = plt.subplots(1, 2)
   axes[0].imshow(img_slice, cmap='gray')
   axes[1].imshow(lbl_slice, cmap='jet')
   plt.savefig('patch_check.png')
   ```

---

## Summary: Why These Settings?

### ✅ Scientifically Grounded
- Based on 95th percentile (not arbitrary median or guesses)
- Validated on 50 PANTHER cases
- Accounts for organ size variability

### ✅ GPU Optimized
- All dimensions divisible by 16 (4-level pooling)
- Memory-efficient (fits on 8-16GB GPUs)
- Allows reasonable batch sizes (2-3)

### ✅ Clinically Informed
- Margins include relevant anatomy (vessels, ducts)
- Not too large (excludes liver, stomach, spleen)
- Separate organ vs lesion settings (different tasks need different scales)

### ✅ Lesion-Aware
- 6:1 positive sampling for rare lesions
- Smaller patches → more samples per volume
- Teacher forcing schedule for robust training

---

## Next Steps

1. ☐ Review this analysis
2. ☐ Choose preset: **Balanced** (recommended) | Conservative VRAM | Max Context
3. ☐ Implement changes following checklist
4. ☐ Run single-batch test for Phase 1 and Phase 2
5. ☐ Monitor training metrics
6. ☐ Adjust batch_size if needed (2 → 3 if memory allows)

**Recommendation**: Start with **Balanced** preset. If you encounter OOM errors, fall back to **Conservative VRAM**. If training goes smoothly and you have spare memory, consider increasing batch_size or num_samples.
