# NAS Architecture Analysis

Records of the Neural Architecture Search process, discovered architecture, training decisions,
and engineering solutions for the bi-level DARTS-based supernet on PANTHER pancreas data.

---

## 1. Search Setup

### Search Algorithm
- **Method**: Bi-level DARTS with Gumbel-Softmax (`hard=True`)
- **Inner loop**: Update network weights (w) on training set
- **Outer loop**: Update architecture params (α) on validation set — `architect.step()` called once per training batch (~40× per epoch)
- **Temperature annealing**: τ: 5.0 → 0.5, decay=0.95 per epoch
- **FLOPs regularizer**: λ=0.01, warmup=5 epochs (λ ramped from 0)

### Training Config (`src/nas_training/config.py`)
```python
arch_lr = 3e-4
arch_betas = (0.5, 0.999)   # DARTS-style Adam for architecture params
tau_init = 5.0
tau_min = 0.5
tau_decay = 0.95
lambda_flops = 0.01
lambda_flops_warmup_epochs = 5
encoder_channels = (64, 128, 256)   # 3-stage search
weight_optimizer = "adamw"
weight_lr = 1e-3
weight_weight_decay = 1e-2
patch_size = (32, 64, 64)
use_sliding_window_val = True
sw_overlap = 0.5
sw_blend_mode = "gaussian"
```

### Script: `examples/train_nas_pancreas.py`
- Data: PANTHER Task-2, 80/20 split (40 train / 10 val)
- Preprocessing: resample → RAS → normalize → binarize label (value=2) → crop patches
- `architect.step()` uses on-the-fly patches; `validate()` uses SWI on full volumes

### Per-Epoch Training Loop (40 batches/epoch)

```
For each training batch:
  STEP 1 — Update weights (w) on training data:
    forward(train_images, tau) → DiceCELoss → backward → weight_optimizer.step()

  STEP 2 — Update architecture (α) on validation data:
    forward(val_images, tau) → DiceCELoss + λ×log(FLOPs/baseline) → backward → arch_optimizer.step()

  tau *= tau_decay  (temperature annealed each batch)

End of epoch:
  validate() on full val volumes with SWI → Dice, IoU
  save checkpoint if best
  print alphas every 5 epochs
```

### Observed Training Progression

```
Epoch  1: FLOPs=0.00G,  Dice=0.000  (warmup, λ=0)
Epoch  7: FLOPs=88.12G, Dice=0.043  (first non-zero Dice)
Epoch 18: FLOPs=86.49G, Dice=0.203  (best checkpoint at linear-penalty run)

Architecture alphas at epoch 18:
  Alpha 0: [0.382, 0.228, 0.389]  ← ops 0 (DW+SE) and 2 (DepthChannelSE) preferred
  Alpha 1: [0.384, 0.240, 0.376]
  Alpha 2: [0.372, 0.255, 0.373]
  → Architecture converging but still soft (not yet discrete)
```

Note: Dice=0.203 at epoch 18 was with linear FLOPs penalty dominating loss (57%).
After switching to log-ratio penalty, Dice convergence was significantly more stable.

### Temperature Schedule
```
Epoch  1: τ=5.0  → soft mixing (all ops used equally)
Epoch 10: τ=3.0  → starting to prefer some ops
Epoch 25: τ=1.5  → mostly using best ops
Epoch 50: τ=0.5  → near-discrete selection (committed architecture)
```

---

## 2. Discovered Architecture

Architecture search discovered the following operation assignment:

| Position | Block | Confidence |
|---|---|---|
| Encoder Stage 0 | GELAN V2 | 65.5% |
| Encoder Stage 1 | SE V2 | 39.8% |
| Encoder Stage 2 | GELAN V2 | 38.6% |
| Bottleneck | DepthChannelSE V2 | 55.4% |
| Decoder Fusion 0 | GELAN V2 | 41.6% |
| Decoder Fusion 1 | SE V2 | 42.8% |
| Decoder Fusion 2 | SE V2 | 53.8% |

**Pattern**: GELAN for spatial feature aggregation (early encoder + shallow decoder),
SE for channel attention (mid encoder + deep decoder), DepthChannelSE at bottleneck.

**Files**: `src/model/nas_discovered_unet.py` (V1), `src/model/nas_discovered_unet_with_res.py` (V2)

---

## 3. Configurable Encoder Depth (V1 → V2)

**Problem**: V1 fixed at exactly 4 encoder channels — `ValueError` when trying 5 or 6 stages.

**Fix**: Both V1 and V2 now support `len(encoder_channels) >= 4`:
- First 3 stages + bottleneck: always NAS-discovered (locked)
- Extra stages: GELAN (encoder) / SE (decoder) — consistent with discovered pattern

```
encoder_channels = [ch0, ch1, ch2, ..., chN-1, chN]
  Stage 0:       GELAN  (NAS-discovered)
  Stage 1:       SE     (NAS-discovered)
  Stage 2:       GELAN  (NAS-discovered)
  Stages 3..N-1: GELAN  (extra encoder)
  Bottleneck:    DepthChannelSE (NAS-discovered, always last)
  Decoder: mirrors in reverse — extra stages use SE, last 3 use GELAN→SE→SE
```

| Feature | V1 `NASDiscoveredUNet` | V2 `NASDiscoveredUNetWithRes` |
|---|---|---|
| Depth/stage | 1–2 conv layers | 3–8 conv layers (`num_res_blocks`) |
| Residual blocks | No | Yes |
| Best for | Fast experiments | Complex anatomy, more capacity |

**Production model** uses V2 with `encoder_channels=[32, 64, 128, 256, 320]`,
`num_res_blocks=2` → **SEUNetWithRes**, 2.448M params, DSC 83.17%.

---

## 4. Engineering Decisions & Bug Fixes

### 4.1 FLOPs Penalty: Linear → Log-Ratio

**Problem**: Linear penalty `L = seg_loss + λ × FLOPs_GigaFLOP` dominated loss (57% at 86 GFLOPs),
making Dice unstable (0.003 ↔ 0.203).

**Fix** (in `src/model/nas/architect.py`):
```
L = seg_loss + λ × log(FLOPs / baseline_flops)
```
- `baseline_flops = 1.0 GigaFLOP`
- Gradient = `λ × (1/FLOPs) × ∂FLOPs/∂α` — adaptive, prevents explosion
- λ = 0.01 works scale-invariantly

**Result**: FLOPs penalty dropped to ~7% of loss; Dice converges stably.
**Tests**: 5/5 passing in `tests/test_architect_log_ratio.py`

---

### 4.2 Validation Data Strategy for architect.step()

**Problem**: `architect.step()` called 40× per epoch — full volumes would cause OOM + 10× slowdown.

**Design evolution**:
1. **Two-loader** (tried): separate patch loader for `architect.step()` + full-volume for `validate()` — worked but duplicated config management.
2. **Single-loader** (final): one full-volume val loader + on-the-fly `_extract_patches_from_batch()`:
   - `architect.step()` → extract patches live → fast, memory-efficient
   - `validate()` → SWI on full volumes → accurate metrics

---

### 4.3 decollate_batch MetaTensor Corruption

**Problem**: `RandCropByPosNegLabeld` on batched dict → `ValueError: Sequence must have length 4, got 3`.

**First attempt**: `decollate_batch` fixed dimensions but caused `AttributeError: 'dict' object has no attribute 'append'` — MetaTensor `_applied_operations` corrupted.

**Final fix** (`src/nas_training/trainer.py`):
```python
for i in range(batch_size):
    item = {"image": val_batch["image"][i], "label": val_batch["label"][i]}
    cropped_all.extend(patch_crop(item))
patched_batch = list_data_collate(cropped_all)
```

---

### 4.4 Experiment Logging on Colab

**Problem**: TensorBoard with Google Drive logs had sync delays — metrics missing during NAS runs.

**Fix**:
- `logger.flush()` every 50 steps
- `config.log_dir = "/content/logs"` (local Colab storage), copy to Drive at end

**W&B integration** (`src/nas_training/wandb_logger.py`):
- Logs `train/loss`, `val/dice`, `arch/flops_gflops`, `arch/temperature` per epoch
- Project: `"NAS-Pancreas-Organ"`
- Enabled real-time monitoring of τ annealing and FLOPs penalty; caught NaN losses early

**Lesson**: Always use local log dir + W&B for Colab NAS training.

---

## 5. Supernet V1 → V2 Design Evolution

### V1 (Full Search) — 10 MixedOps, 30 alphas
- Decoder upsampling also searched: 3 upsample candidates × 3 decoder stages = 6 extra MixedOps
- Search space: 3^10 = 59,049 architectures
- **Problem**: V1 showed validation degradation (Dice 0.1198 → 0.0780 after epoch 53) — 30 alphas overfitting on small validation set (10 cases)

### V2 (Simplified Search) — 7 MixedOps, 21 alphas
- Decoder upsampling **fixed** to `DepthwiseSeparableTransposeConv3d` (not searched)
- Rationale: upsampling is primarily geometric (spatial expansion), not semantic — no need to search
- Search space: 3^7 = 2,187 architectures (27× smaller)
- ~30% faster per epoch, more stable alpha convergence

**The discovered architecture (Section 2) comes from V2.**

| Aspect | V1 | V2 |
|---|---|---|
| MixedOps | 10 | 7 |
| Alphas | 30 | 21 |
| Decoder upsampling | Searched (3 options) | Fixed (DW-Sep TransposeConv) |
| Search space | 59,049 | 2,187 |
| Outcome | Overfitting (val degradation) | Stable convergence |

---
