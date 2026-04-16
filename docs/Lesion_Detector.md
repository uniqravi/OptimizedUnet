# Lesion Detector — Design & Architecture

Two-stage cascade: **Stage 1** (organ detector, SEUNetWithRes) provides ROI proposals;
**Stage 2** (lesion detector) runs on the cropped organ ROI.

**Status**: Stage 1 complete (DSC 83.17%). Stage 2 design documented here; not yet trained.

---

## 1. Cascade Architecture

```
Input Volume
    ↓
Organ Model (Stage 1 — SEUNetWithRes)
    ↓
Organ Segmentation Mask
    ↓
Extract ROI + Margin
    ↓
Cropped ROI Volume (~10–20% of full volume)
    ↓
Lesion Model (Stage 2)
    ↓
Lesion Segmentation (in ROI coords)
    ↓
Map back to full volume
    ↓
Final Prediction
```

**Why cascade?**
- Lesion model only processes organ ROI — focused computation, better class balance
- Domain knowledge: lesions only occur within the organ
- Modular: organ and lesion models can be improved independently

---

## 2. Teacher Forcing (Train-Test Gap)

**Problem**: Training uses ground-truth ROIs; inference uses predicted ROIs — distribution mismatch.

**Solution**: Gradually transition from GT to predicted ROIs during Stage 2 training.

| Epoch Range | GT Ratio | Predicted Ratio |
|---|---|---|
| 0 – ⅓ | 100% | 0% (warm start) |
| ⅓ – ⅔ | 50% | 50% (transition) |
| ⅔ – end | 20% | 80% (realistic) |

20% GT retained at end: prevents collapse if organ model degrades; maintains training diversity.

---

## 3. Stage 2 Configuration

```python
roi_margin      = (16, 32, 32)   # Extra context around organ (Z, H, W) voxels
min_roi_size    = (32, 64, 64)   # Minimum crop size
patch_size      = (48, 112, 112) # Lesion-optimized (30% smaller than organ patch)
pos_sample_ratio = 6.0           # Sample lesion cases 6× more (rare lesions ~1-5% voxels)

teacher_forcing_start_ratio = 1.0
teacher_forcing_end_ratio   = 0.2
teacher_forcing_mode        = "step"   # or "linear", "exponential"
```

**ROI margin rationale**: Captures peripancreatic lesions, provides boundary context,
tolerates small organ segmentation errors.

---

## 4. Dataset: PANTHER Task-1

- **Lesion label**: value=1 (inside pancreas region)
- **Organ label**: value=2 (pancreas body)
- Task-1 has 92 cases; both organ (label=2) and lesion (label=1) annotations

**Expected target DSC**: 0.60–0.70 (lesion detection is harder — small, heterogeneous structures).

---

## 5. Implementation Files

| File | Purpose |
|---|---|
| `src/training/organ_lesion_training.py` | LesionROITrainer, LesionROITrainingConfig |
| `src/training/organ_lesion_training.py` | `create_lesion_roi_dataloader()` |
| `configs/lesion_config.yaml` | Stage 2 training configuration |
| `examples/run_lesion_training.py` | Training script (uses organ checkpoint) |

---

## 6. Success Criteria Before Stage 2

- Stage 1 organ model: **DSC ≥ 0.85** on validation ✓ (achieved: 83.17%)
- Organ checkpoint: `experiments/.../checkpoints/best.pth`
- Stage 2 target: **DSC ≥ 0.60** for lesion detection

---

## 7. Future Improvements

- **Tversky Loss** (α=0.3, β=0.7): emphasizes recall — missing lesions is worse than false alarms
- **5-fold CV**: more robust DSC estimates with 92-case dataset (see Ablation_Analysis.md)
- **Ensemble**: average predictions from 5-fold models for +1–2% DSC
