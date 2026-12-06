#!/usr/bin/env bash
# One-time setup: create private Kaggle batch + checkpoint datasets and patch kernel metadata.
set -euo pipefail

: "${KAGGLE_USERNAME:?Export KAGGLE_USERNAME first}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BATCH_DIR="$ROOT/.kaggle_upload/batches"
CKPT_DIR="$ROOT/.kaggle_upload/checkpoints"

mkdir -p "$BATCH_DIR" "$CKPT_DIR"

# Placeholder batch so the dataset can exist before first retrain
if [[ ! -f "$ROOT/train.txt" ]]; then
  echo "train.txt missing — generate splits first"
  exit 1
fi

# Tiny placeholder CSV (first 5 train lines) — replaced on real retrain
{
  echo "image_id,label"
  head -n 5 "$ROOT/train.txt" | awk -F/ '{print $0","$1}'
} > "$BATCH_DIR/batch_00.csv"
cp -f "$ROOT/train.txt" "$BATCH_DIR/"
cp -f "$ROOT/test.txt" "$BATCH_DIR/"
cat > "$BATCH_DIR/dataset-metadata.json" <<EOF
{
  "title": "FA23-BCS-116 Food101 Batches",
  "id": "${KAGGLE_USERNAME}/fa23-bcs-116-food101-batches",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

# Checkpoint dataset starts with splits only (no model.pt yet)
cp -f "$ROOT/train.txt" "$CKPT_DIR/"
cp -f "$ROOT/test.txt" "$CKPT_DIR/"
echo "0" > "$CKPT_DIR/BUILD_NUMBER"
# tiny placeholder metrics
cat > "$CKPT_DIR/metrics.json" <<'EOF'
{
  "accuracy": 0.0,
  "model_version": "build-0",
  "trained_on_batch": "none",
  "gpus": 2,
  "train_minutes": 0.0,
  "student_id": "FA23-BCS-116"
}
EOF
# Note: omit model.pt so train.py treats first run as cold start
cat > "$CKPT_DIR/dataset-metadata.json" <<EOF
{
  "title": "FA23-BCS-116 Food101 Checkpoints",
  "id": "${KAGGLE_USERNAME}/fa23-bcs-116-food101-checkpoints",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

# Patch kernel metadata
sed "s/KAGGLE_USERNAME/${KAGGLE_USERNAME}/g" \
  "$ROOT/kaggle/kernel-metadata.json.template" > "$ROOT/kaggle/kernel-metadata.json" 2>/dev/null \
  || sed -i "s/KAGGLE_USERNAME/${KAGGLE_USERNAME}/g" "$ROOT/kaggle/kernel-metadata.json"

cp -f "$ROOT/train.txt" "$ROOT/kaggle/train.txt"
cp -f "$ROOT/test.txt" "$ROOT/kaggle/test.txt"

if kaggle datasets status "${KAGGLE_USERNAME}/fa23-bcs-116-food101-batches" >/dev/null 2>&1; then
  kaggle datasets version -p "$BATCH_DIR" -m "init" --dir-mode zip
else
  kaggle datasets create -p "$BATCH_DIR" --dir-mode zip
fi

if kaggle datasets status "${KAGGLE_USERNAME}/fa23-bcs-116-food101-checkpoints" >/dev/null 2>&1; then
  kaggle datasets version -p "$CKPT_DIR" -m "init" --dir-mode zip
else
  kaggle datasets create -p "$CKPT_DIR" --dir-mode zip
fi

echo "Datasets ready. Next: kaggle kernels push -p $ROOT/kaggle"
