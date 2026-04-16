#!/usr/bin/env bash
# ============================================================
# Full Benchmark Pipeline: Train → Evaluate → Report
# ============================================================
#
# Edit the DATA_DIRS and OUTPUT_DIR below, then run:
#   chmod +x src/benchmark/run_all_benchmark.sh
#   ./src/benchmark/run_all_benchmark.sh
#
# For Colab: run each training command individually (separate sessions)
# since training 18 models × epochs would timeout in one session.
#
# ─── Prerequisites ───────────────────────────────────────────
#   pip install monai ptflops matplotlib pandas
#   source venv/bin/activate
#
# ─── Runtime estimate (A100 GPU, 200 epochs) ─────────────────
#   monai_unet      ~ 1.5h / dataset
#   attention_unet  ~ 2.0h / dataset
#   unet_plusplus   ~ 2.5h / dataset
#   unetr           ~ 3.0h / dataset
#   swinunetr       ~ 3.5h / dataset
#   se_with_res     ~ 2.0h / dataset
#   Total           ~ 45h across 3 datasets (run in parallel if possible)
# ============================================================

set -e  # Exit on any error

# ─── Configuration ───────────────────────────────────────────
# Task-1: standard ImagesTr / LabelsTr structure
PANTHER_T1_IMAGE_DIR="/content/drive/MyDrive/AI_ML_CLass/Research/MRIRealTimeCancerSegment/data/pantherData/ImagesTr"
PANTHER_T1_LABEL_DIR="/content/drive/MyDrive/AI_ML_CLass/Research/MRIRealTimeCancerSegment/data/pantherData/LabelsTr"

# Task-2: non-standard image/ + label/ structure
PANTHER_T2_IMAGE_DIR="/content/drive/MyDrive/AI_ML_CLass/Research/MRIRealTimeCancerSegment/data/image"
PANTHER_T2_LABEL_DIR="/content/drive/MyDrive/AI_ML_CLass/Research/MRIRealTimeCancerSegment/data/label"

# UW-Madison: root dir containing data_dicts.json
UW_MADISON_DIR="/path/to/uw_madison_prepared"   # update with your Colab path

OUTPUT_DIR="./experiments/benchmark"
RESULTS_DIR="./experiments/benchmark_results"
EPOCHS=200
DEVICE="cuda"

# Models to benchmark (remove any you want to skip)
MODELS="monai_unet attention_unet unet_plusplus unetr swinunetr se_with_res"

# Datasets to benchmark (remove any you want to skip)
DATASETS="panther_t1 panther_t2 uw_madison"

# ─── Helpers ─────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BENCHMARK_DIR="$SCRIPT_DIR"

run_python() {
    cd "$PROJECT_ROOT" && python "$@"
}

# ============================================================
# PHASE 0: Parameter Count (no training, ~5 min)
# ============================================================
echo ""
echo "========================================================"
echo " PHASE 0: Parameter Count + GFLOPs + Latency"
echo "========================================================"
mkdir -p "$RESULTS_DIR"

run_python "$BENCHMARK_DIR/count_parameters.py" \
    --output "$RESULTS_DIR/params_table.csv" \
    --device "$DEVICE"

echo "Phase 0 complete. See: $RESULTS_DIR/params_table.csv"


# ============================================================
# PHASE 1: Training
# ============================================================
echo ""
echo "========================================================"
echo " PHASE 1: Training (6 models × 3 datasets = 18 runs)"
echo "========================================================"

# Build path args string per dataset (panther uses --image_dir/--label_dir,
# uw_madison uses --data_dir)
get_path_args() {
    case "$1" in
        panther_t1)
            echo "--image_dir \"$PANTHER_T1_IMAGE_DIR\" --label_dir \"$PANTHER_T1_LABEL_DIR\""
            ;;
        panther_t2)
            echo "--image_dir \"$PANTHER_T2_IMAGE_DIR\" --label_dir \"$PANTHER_T2_LABEL_DIR\""
            ;;
        uw_madison)
            echo "--data_dir \"$UW_MADISON_DIR\""
            ;;
    esac
}

for DATASET in $DATASETS; do
    PATH_ARGS=$(get_path_args "$DATASET")
    for MODEL in $MODELS; do
        CKPT_PATH="$OUTPUT_DIR/$DATASET/$MODEL/best_model.pth"
        if [ -f "$CKPT_PATH" ]; then
            echo "  [SKIP] $MODEL / $DATASET — checkpoint already exists"
            continue
        fi
        echo ""
        echo "  Training: $MODEL on $DATASET"
        echo "  ─────────────────────────────────────────────"
        eval run_python "$BENCHMARK_DIR/train_benchmark.py" \
            --model      "$MODEL" \
            --dataset    "$DATASET" \
            $PATH_ARGS \
            --output_dir "$OUTPUT_DIR" \
            --epochs     "$EPOCHS" \
            --device     "$DEVICE"
    done
done

echo "Phase 1 complete."


# ============================================================
# PHASE 2: Evaluation
# ============================================================
echo ""
echo "========================================================"
echo " PHASE 2: Evaluation — DSC on validation set"
echo "========================================================"

for DATASET in $DATASETS; do
    PATH_ARGS=$(get_path_args "$DATASET")
    for MODEL in $MODELS; do
        EVAL_CSV="$RESULTS_DIR/${DATASET}_${MODEL}_eval.csv"
        if [ -f "$EVAL_CSV" ]; then
            echo "  [SKIP] $MODEL / $DATASET — eval CSV already exists"
            continue
        fi
        echo ""
        echo "  Evaluating: $MODEL on $DATASET"
        eval run_python "$BENCHMARK_DIR/evaluate_benchmark.py" \
            --model             "$MODEL" \
            --dataset           "$DATASET" \
            $PATH_ARGS \
            --auto_checkpoint   "$OUTPUT_DIR" \
            --output_dir        "$RESULTS_DIR" \
            --device            "$DEVICE"
    done
done

echo "Phase 2 complete."


# ============================================================
# PHASE 3: Generate Report
# ============================================================
echo ""
echo "========================================================"
echo " PHASE 3: Generate Comparison Report + Plots"
echo "========================================================"

run_python "$BENCHMARK_DIR/generate_report.py" \
    --results_dir "$RESULTS_DIR" \
    --params_csv  "$RESULTS_DIR/params_table.csv" \
    --output_dir  "$RESULTS_DIR"

echo ""
echo "========================================================"
echo " BENCHMARK COMPLETE"
echo "========================================================"
echo ""
echo "Results:"
echo "  Table  : $RESULTS_DIR/final_comparison.csv"
echo "  Plot 1 : $RESULTS_DIR/dsc_bar_chart.png"
echo "  Plot 2 : $RESULTS_DIR/params_vs_dsc.png"
echo ""
