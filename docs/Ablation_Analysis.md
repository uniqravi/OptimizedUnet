# Ablation Analysis

Records of architectural experiments, variant comparisons, and improvement attempts
across all datasets. Each section documents what was tried, why, and what was learned.

---

## PANTHER Task-1 — Early Architecture Experiments (Nov 2025)

### Baseline Comparison: SE, ChannelDepth, NAS-Discovered (200 epochs)

First round of training on 50-case PANTHER Task-2 (40 train / 10 val), all models with same config:
encoder channels [64,128,256,512], AdamW lr=1e-3, patch (64,128,192), DiceCE 0.7/0.3.

| Model | Params | Best DSC | Plateau Epoch | Notes |
|---|---|---|---|---|
| SE-UNet | 690K | 24.66% | ~70 | Channel attention only |
| ChannelDepth-UNet | 691K | 26.43% | ~70 | Channel + depth attention |
| NAS-Discovered (V2) | 946K | ~33% | ~100 | Mixed GELAN+SE+DepthChannelSE |

**Root cause of plateau**: All architectures used a single conv layer per stage with no residual connections — insufficient depth for learning complex pancreas anatomy. This drove the addition of `num_res_blocks` in SEUNetWithRes.

**Key finding**: NAS-discovered architecture outperformed hand-designed variants by 25–33% despite only 37% more parameters — architectural design matters more than raw parameter count.

---

## PANTHER Task-1 — Architecture Variants

### MobileNetV3-UNet (Accuracy Improvement Attempt)

**Motivation**: Explore whether MobileNetV3-style inverted residuals (expand → depthwise → SE →
project) could improve Task-1 accuracy over the baseline SEUNetWithRes while keeping parameters
low.

**Architecture**: MobileNetV3-UNet uses h-swish activation, inverted residual blocks (MBConv),
and a lightweight decoder (ConvTranspose3d → concat → 1×1 fusion → single InvertedResidual).
Three variants were implemented:

| Variant | Params | Notes |
|---|---|---|
| Small | 725 K | Edge/real-time target |
| Large | 3.8 M | Best accuracy/speed balance |
| XLarge | custom | Maximum accuracy |

**Key design choices**:
- h-swish replaces PReLU: `x × ReLU6(x+3) / 6` — no exponential, hardware-friendly
- Inverted residual: expand channels → depthwise spatial → SE channel gate → linear projection
- Linear bottleneck (no activation after pointwise) — prevents information loss on channel change

**Implementation**:
- Building blocks: `src/model/network_building_block/mobilenetv3_blocks.py`
- Full model: `src/model/mobilenetv3_unet.py`
- Config: `configs/mobilenetv3_unet.yaml`
- Tests: `tests/test_mobilenetv3_blocks.py`, `tests/test_mobilenetv3_unet.py` (all passing)

**Training config** (AdamW + Cosine Annealing):
```bash
python examples/run_organ_training.py \
    --config configs/mobilenetv3_unet.yaml \
    --image_dir /path/to/pantherData/ImagesTr \
    --label_dir /path/to/pantherData/LabelsTr
```

```yaml
optimizer: adamw
learning_rate: 0.003
weight_decay: 0.001
lr_scheduler: cosine
warmup_epochs: 10
num_epochs: 300
batch_size: 2
patch_size: [64, 128, 192]
```

**Outcome**: Pre-training exploration — results to be filled in after training runs.
Final production model remained SEUNetWithRes (DSFS, 2.448 M params, DSC 83.17%).

---

## Preprocessing Pipeline — Bug Fixes & Order Analysis

### Anisotropic Stride Strategy

**Background**: MRI spacing (1.0, 1.0, 2.0) mm — Z is 2× coarser than X/Y. Isotropic stride (2,2,2) at all stages makes Z 4× coarser after first downsample, increasing anisotropy.

**nnUNet recommendation**: Use stride (1,2,2) at Stage 1 to equalize spacing before isotropic downsampling:
```
Input:  spacing (2.0, 1.0, 1.0) mm
Stage 1 (stride 1,2,2): spacing (2.0, 2.0, 2.0) mm  ← equalized!
Stage 2+ (stride 2,2,2): standard isotropic downsampling
```

**Side effect on patches**: Patch (64,128,128) → (64,64,64) after first downsample — becomes a perfect cube, ideal for subsequent isotropic processing.

**Status**: Analysis documented; not yet verified whether current production model uses (1,2,2) or (2,2,2) first-stage stride. Check `nas_discovered_unet_with_res.py`. Estimated +1–2% DSC if not yet applied.

---

### Augmentation Order Investigation

**Problem identified**: Two issues found in `src/preprocessing/pipline_tranformation.py`:

1. **Double normalization bug** (fixed) — `NormalizeIntensityd` appeared in both
   `get_common_prep_processing()` and `get_complete_training_transformations()`, normalizing the
   full volume twice before any cropping. **Fixed**: removed `NormalizeIntensityd` from
   `get_common_prep_processing()` so normalization happens exactly once.

2. **Pipeline order** — current order is `normalize full volume → crop → augment`.
   nnUNet v2 recommendation is `crop → normalize patch → augment`, which gives:
   - ~15× faster spatial augmentations (operate on patch, not full volume)
   - Per-patch normalization → more consistent augmentation effects
   - ~50% less GPU memory during augmentation

**Current implementation** (`pipline_tranformation.py`):
```
pre (load → orient → resample) → binary label → normalize full vol → crop patch → augment
```

**nnUNet v2 recommended order**:
```
pre (load → orient → resample) → binary label → crop patch → normalize patch → augment
```

**Status**: Double-norm bug fixed. Reordering (crop before normalize) not yet implemented —
potential future improvement worth ~2-3% Dice gain on external datasets.

---

## PANTHER Task-1 — SE Block Adaptive Reduction Ratio

### SE Block Squeeze Ratio Analysis

**Motivation**: Fixed `reduction_ratio=16` causes severe information bottleneck at early encoder
stages with low channel counts. With only 2–4 squeezed channels, the SE block cannot learn
meaningful channel relationships.

**Problem** (channels `[32, 64, 128, 256, 320]`):

| Stage | Channels | Squeezed (ratio=16) | Status |
|---|---|---|---|
| 1 | 32 | 2 | Too aggressive |
| 2 | 64 | 4 | Too aggressive |
| 3 | 128 | 8 | Borderline |
| 4 | 256 | 16 | Good |
| 5 | 320 | 20 | Good |

**Proposed fix — adaptive ratio**:
- Channels ≤ 32 → `reduction_ratio = 4` (8 squeezed)
- Channels ≤ 64 → `reduction_ratio = 8` (8 squeezed)
- Channels > 64 → `reduction_ratio = 16` (standard)

**Parameter cost**: ~896 extra params (+0.04% of 2.448M total) — negligible.

**Implementation**: `src/model/unet_architecture/se_encoder_stage_v2.py` — replace fixed
`reduction_ratio` with adaptive lookup before `SqueezeExtensionBlock3D` construction.

**Expected benefit**: Minor (+1–2% DSC). Fix training config (LR, batch size) first — those
are the dominant factors.

---

## NAS Search Space — GLENBlock3D vs ELAN Selection

**Decision**: GLENBlock3D chosen as the GELAN candidate in the NAS search space.

| Metric | GLENBlock3D | ELAN | Winner |
|---|---|---|---|
| Parameters (16→32 ch) | 908 | 40,615 | GLENBlock3D (45× fewer) |
| FLOPs (16→32 ch) | 210 M | 10,570 M | GLENBlock3D (50× fewer) |
| YOLOv9 alignment | 71.4% | 71.4% | Tie |
| Multi-scale (SPP) | Yes (5/9/13 kernels) | No | GLENBlock3D |
| Dense connections | No | Yes | ELAN |

**Why GLENBlock3D wins for NAS**: The FLOPs regularizer would heavily penalize ELAN (10.5B FLOPs vs 210M), effectively excluding it from selection. GLENBlock3D's SPP captures multi-scale spatial context critical for 3D MRI. ELAN's dense connections add value in unconstrained settings but not under FLOPs penalty.

---

## PANTHER Task-1 — BatchNorm Gradient Fix

**Experiment**: SE-UNet with Residual Blocks + Adaptive Skip Fusion  
**Baseline (Pre-BN)**: Run `plateau_lr3e4`, Epochs 201–297, ReduceLROnPlateau — DSC plateaued at ~0.79  
**Fixed (Post-BN)**: Run `withBNGradfix`, Epochs 298–401, Polynomial LR

### Three BN modifications applied

| Location | Before | After |
|---|---|---|
| AttentionGate3D skip projections | No normalization | Per-branch BN on W_enc and W_dec |
| Decoder Stem | `ConvTranspose3d → Conv3d → PReLU` | `ConvTranspose3d → Conv3d(bias=False) → BN → PReLU` |
| Output Head | `Conv3d(32→2, k=1)` | `BN(32) → Conv3d(32→2, k=1)` |

### Results

| Metric | Pre-BN (Ep 240–297) | Post-BN (Ep 350–401) |
|---|---|---|
| Best validation DSC | 0.8239 | 0.8166 (still improving) |
| DSC improvement rate/epoch | 0.000077 (flat) | **0.001751 (22.8× faster)** |
| Output head gradients | Dead (≈ 0) | Healthy (7.86) |
| Skip fusion gradient range | 1.09–50.69 (exploding) | 0.17–6.94 (controlled, 80–86% reduction) |

**Root cause**: Without BN before the final 1×1 conv, unbounded decoder feature magnitudes caused the output head gradients to vanish. The AttentionGate3D computed attention from unnormalized projections, causing skip fusion gradients 50× larger than the bottleneck — destructively interfering with encoder weights.

---

## Training Pipeline — nnUNet Alignment

**Context**: Initial pipeline (Nov 2025) had 20% nnUNet compliance. Baseline DSC was ~33%.  
After fixes the production model reached 83.17% DSC.

### Key gaps identified and resolution

| Component | Initial | nnUNet Target | Resolution |
|---|---|---|---|
| Dice/CE weights | 0.7/0.3 | 0.5/0.5 | Fixed to 0.5/0.5 |
| Optimizer | AdamW lr=1e-3 | SGD+Nesterov lr=0.01 | **AdamW kept** — performed better on this dataset |
| LR scheduler | Cosine 200 ep | Poly decay 1000 ep | Poly LR added as option |
| Foreground sampling | No oversampling | 50% foreground | `pos=5, neg=1` in RandCropByPosNegLabeld |
| Augmentations | 2/9 present | All 9 | Full pipeline added (noise, blur, contrast, gamma, low-res sim) |
| Training length | 200 epochs | 1000 epochs | Increased to 300+ epochs |

**Critical lesson**: nnUNet recommends SGD+Nesterov, but AdamW proved more effective on the PANTHER dataset (small dataset, 40–74 cases). Always validate optimizer choice empirically rather than blindly following nnUNet defaults.

---

## NAS Training — Bug Fixes

### Experiment Logging & Debugging Approach

**Problem**: TensorBoard on Google Colab had file sync delays with Google Drive — event files
not flushing, metrics appearing delayed or missing during NAS training runs.

**Fixes applied** (in `src/nas_training/trainer.py`):
1. Added `logger.flush()` calls every 50 steps (not just at epoch end)
2. Moved log dir to local Colab storage during training:
   ```python
   config.log_dir = "/content/logs"  # Fast local, not Drive
   ```
   Then manually copied to Drive at end of run for backup.

**W&B integration** (added alongside TensorBoard):
- `src/nas_training/wandb_logger.py` — `WandBLogger` class
- Logs: `train/loss`, `val/dice`, `val/iou`, `arch/flops_gflops`, `arch/temperature` per epoch
- Project: `"NAS-Pancreas-Organ"`
- Benefits over TensorBoard on Colab: cloud-based, real-time, no sync issues

**What this enabled for debugging**:
- Watched Gumbel temperature annealing (`tau`) decay in real time
- Monitored FLOPs penalty (`arch/flops_gflops`) to detect if λ was too aggressive
- Caught NaN losses early (run stopped, new run started with lower LR)
- Compared multiple architecture search runs side-by-side in W&B dashboard

**Lesson**: Always use `log_dir="/content/logs"` + W&B for Colab NAS training.
TensorBoard-only with Google Drive logs causes silent data loss during long runs.

---

### decollate_batch MetaTensor Corruption (architect.step() Patch Extraction)

**Problem**: Applying `RandCropByPosNegLabeld` directly to a batched dict caused:
```
ValueError: Sequence must have length 4, got 3.
```
MONAI crop transforms expect `(C, D, H, W)` but the batched input was `(B, C, D, H, W)`.

**First attempt** — `decollate_batch` fixed the dimension issue but introduced:
```
AttributeError: 'dict' object has no attribute 'append'
```
`decollate_batch` corrupted MetaTensor `_applied_operations` (dict instead of list).

**Final fix** — manual batch indexing (in `src/nas_training/trainer.py`):
```python
for i in range(batch_size):
    item = {"image": val_batch["image"][i], "label": val_batch["label"][i]}
    cropped_all.extend(patch_crop(item))
patched_batch = list_data_collate(cropped_all)
```
Direct indexing preserves MetaTensor structure; no metadata corruption.

**Status**: Fixed. Pattern applies wherever MONAI crop transforms are applied post-collation.

---

## Evaluation Methodology — Future Exploration

### 5-Fold Cross-Validation + Ensembling

**Motivation**: Current evaluation uses a single 80/20 deterministic split. With small datasets
(92 cases Task-1, 40 cases Task-2), a single split is sensitive to which cases land in validation.
5-fold CV would give more robust DSC estimates and multiple models that can be ensembled.

**What to try**:

1. **5-fold split** using `sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=42)`
2. **Train 5 models** sequentially via `run_organ_training.py` with per-fold data dicts
3. **Report** `mean_dice ± std_dice` across folds (standard for MICCAI/medical imaging papers)
4. **Ensemble inference**: average softmax outputs from all 5 checkpoints → typically +1–2% DSC

**Implementation approach**:
```python
from sklearn.model_selection import KFold
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(all_dicts)):
    config.experiment_name = f"organ_fold{fold_idx+1}"
    trainer.train(train_dicts, val_dicts)
```

**Save fold splits** to `kfold_splits.json` for reproducibility.

**Resource cost**: 5× training time (~10–15 hours per dataset on Colab). Run folds in parallel
on multiple GPUs if available.

**When to use**: After final architecture is locked — use k-fold to produce the definitive
thesis DSC numbers with confidence intervals.

---

## Inference & Deployment — Future Exploration

### ONNX Export + Post-Processing Pipeline

**Motivation**: The current evaluation pipeline runs PyTorch inference directly. Converting to ONNX
could yield 2-5× faster inference without changing model weights, and post-processing
(connected-component filtering) could clean up false-positive noise in segmentation masks.

**What to try**:

1. **ONNX Export** (`examples/export_and_inference.py`):
   - Export trained SEUNetWithRes checkpoint via `ModelExporter` (`src/postprocessing/`)
   - `opset_version=17`, `simplify=True`, `dynamic_axes=True`
   - Verify ONNX output matches PyTorch (max diff < 1e-4)

2. **ONNX Runtime Inference** (`ONNXInferenceEngine`):
   - CPU target: 50–100 ms/volume; GPU target: 10–30 ms/volume
   - Compare against current PyTorch SWI inference time

3. **Post-Processing** (`MaskPostProcessor`):
   - **Single organ** (pancreas): `keep_largest_component(connectivity=26)`
   - **Noise removal**: `remove_small_components(min_size=100)`
   - **Interior cleanup**: `fill_holes(max_hole_size=50)`
   - Measure DSC before vs after post-processing to quantify benefit

**Existing evaluate script**: `src/evaluate/evaluate_onnx_postprocessing.py`
(3-stage comparison: PyTorch → ONNX → PostProc)

**Expected benefit**: Faster deployment inference; potentially +0.5–1% DSC from
removing small false-positive islands.

---

## Loss Function Variants — Future Exploration

**Current production**: MONAI `DiceCELoss` (CE + Dice, equal weighting) for all datasets.

Three alternative loss functions worth exploring, especially for the lesion detector (Stage 2):

### Generalized Dice Loss (GDL)
- Weights each class inversely proportional to its volume²: `w_c = 1 / volume_c²`
- Prevents large structures from dominating when multiple structures of very different sizes coexist
- **When to try**: If lesion class is extremely small and DiceCE under-segments it
- Implementation: `src/model/network_building_block/dice_loss.py`

### Focal + Dice Loss
- Focal component down-weights easy examples: `-α × (1 - p_t)^γ × log(p_t)`, γ=2.0
- Focuses training on hard-to-segment voxels
- **When to try**: Noisy annotations or hard-to-delineate lesion boundaries
- Implementation: `src/model/network_building_block/hybrid_loss.py`

### Tversky Loss
- Generalizes Dice with adjustable FP/FN penalty: `TP / (TP + α×FP + β×FN)`
- `α=β=0.5` → equivalent to Dice; `α=0.3, β=0.7` → emphasizes recall (don't miss lesions)
- **When to try**: Lesion detection where missing a lesion (FN) is worse than a false alarm (FP)
- Implementation: `src/model/network_building_block/hybrid_loss.py`

**Priority**: Fix training config (LR, batch size) first. Loss function variants are secondary.

---
