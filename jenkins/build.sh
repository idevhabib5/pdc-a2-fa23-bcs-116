#!/usr/bin/env bash
# Jenkins Freestyle Execute shell script for FA23-BCS-116 Food-101 pipeline.
# Required Jenkins env / credentials (Credentials Binding):
#   KAGGLE_API_TOKEN (or KAGGLE_KEY + KAGGLE_USERNAME)
#   DOCKERHUB_USER, DOCKERHUB_TOKEN
#   APP_URL (default http://127.0.0.1:8000)
#   IMAGE_NAME (default habiiib/fa23-bcs-116-food101)
#   CONTAINER_NAME (default pdc-a2-fa23-bcs-116 — must match the live EC2 container)
set -euo pipefail

APP_URL="${APP_URL:-http://127.0.0.1:8000}"
IMAGE_NAME="${IMAGE_NAME:-habiiib/fa23-bcs-116-food101}"
CONTAINER_NAME="${CONTAINER_NAME:-pdc-a2-fa23-bcs-116}"
HOST_PORT="${HOST_PORT:-8000}"
BATCH_SLUG="${BATCH_SLUG:-fa23-bcs-116-food101-batches}"
CKPT_SLUG="${CKPT_SLUG:-fa23-bcs-116-food101-checkpoints}"
KERNEL_SLUG="${KERNEL_SLUG:-fa23-bcs-116-food101-train}"
WORKSPACE="${WORKSPACE:-$(pwd)}"
BUILD_NUMBER="${BUILD_NUMBER:-0}"
KAGGLE_USERNAME="${KAGGLE_USERNAME:-habiburrehman123}"
DOCKERHUB_USER="${DOCKERHUB_USER:-habiiib}"

mkdir -p "$HOME/.kaggle"
TOKEN_FILE="$HOME/.kaggle/access_token"
# Kaggle CLI 2.x expects KAGGLE_API_TOKEN to be a *file path*, not the raw KGAT string.
# Jenkins Credentials may inject either the raw token or a path.
if [[ -n "${KAGGLE_API_TOKEN:-}" && -f "${KAGGLE_API_TOKEN}" ]]; then
  export KAGGLE_API_TOKEN
elif [[ -n "${KAGGLE_API_TOKEN:-}" ]]; then
  printf '%s\n' "$KAGGLE_API_TOKEN" > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
  export KAGGLE_API_TOKEN="$TOKEN_FILE"
elif [[ -f "$TOKEN_FILE" ]]; then
  export KAGGLE_API_TOKEN="$TOKEN_FILE"
elif [[ -f "$HOME/.kaggle/kaggle.json" ]]; then
  :
elif [[ -n "${KAGGLE_KEY:-}" ]]; then
  printf '{"username":"%s","key":"%s"}\n' "$KAGGLE_USERNAME" "$KAGGLE_KEY" > "$HOME/.kaggle/kaggle.json"
  chmod 600 "$HOME/.kaggle/kaggle.json"
else
  echo "Missing Kaggle credentials. Set KAGGLE_API_TOKEN or place ~/.kaggle/access_token."
  exit 1
fi
export KAGGLE_USERNAME
echo "==> Kaggle auth via KAGGLE_API_TOKEN=$KAGGLE_API_TOKEN"

cd "$WORKSPACE"

echo "==> Detecting batch files changed in latest commit"
# Prefer HEAD~1..HEAD (assignment). Fall back for shallow clones / first build.
CHANGED="$(git diff --name-only HEAD~1 HEAD -- data/ 2>/dev/null || true)"
if [[ -z "${CHANGED//[[:space:]]/}" ]]; then
  CHANGED="$(git show --name-only --pretty='' HEAD -- data/ 2>/dev/null || true)"
fi
echo "$CHANGED"
BATCH_FILE=""
while IFS= read -r f; do
  [[ -z "$f" ]] && continue
  case "$f" in
    data/*.csv) BATCH_FILE="$f" ;;
  esac
done <<< "$CHANGED"

if [[ -z "$BATCH_FILE" ]]; then
  echo "No data/*.csv changed in latest commit — skipping retrain."
  exit 0
fi

# Basic CSV sanity (image_id,label required)
HEADER="$(head -n1 "$WORKSPACE/$BATCH_FILE" | tr -d '\r')"
if [[ "$HEADER" != "image_id,label" ]]; then
  echo "Invalid batch CSV header (expected image_id,label): $HEADER"
  exit 1
fi

echo "==> Batch file: $BATCH_FILE"
BATCH_NAME="$(basename "$BATCH_FILE" .csv)"

# Patch kernel metadata with real Kaggle username
META="$WORKSPACE/kaggle/kernel-metadata.json"
sed -i "s/KAGGLE_USERNAME/${KAGGLE_USERNAME}/g" "$META"

# Ensure splits are available to the kernel push directory
cp -f "$WORKSPACE/train.txt" "$WORKSPACE/kaggle/train.txt"
cp -f "$WORKSPACE/test.txt" "$WORKSPACE/kaggle/test.txt"
echo "$BUILD_NUMBER" > "$WORKSPACE/kaggle/BUILD_NUMBER"

# Stage batch dataset contents
BATCH_DIR="$WORKSPACE/.kaggle_upload/batches"
CKPT_DIR="$WORKSPACE/.kaggle_upload/checkpoints"
rm -rf "$BATCH_DIR"
mkdir -p "$BATCH_DIR"
cp -f "$WORKSPACE/$BATCH_FILE" "$BATCH_DIR/"
cp -f "$WORKSPACE/train.txt" "$BATCH_DIR/"
cp -f "$WORKSPACE/test.txt" "$BATCH_DIR/"
# Keep a dataset-metadata.json for versioning
cat > "$BATCH_DIR/dataset-metadata.json" <<EOF
{
  "title": "FA23-BCS-116 Food101 Batches",
  "id": "${KAGGLE_USERNAME}/${BATCH_SLUG}",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

echo "==> Uploading batch dataset version"
if kaggle datasets status "${KAGGLE_USERNAME}/${BATCH_SLUG}" >/dev/null 2>&1; then
  kaggle datasets version -p "$BATCH_DIR" -m "Jenkins build ${BUILD_NUMBER} ${BATCH_NAME}" --dir-mode zip
else
  kaggle datasets create -p "$BATCH_DIR" --dir-mode zip
fi

echo "==> Waiting for batch dataset to be ready"
DEADLINE=$((SECONDS + 600))
while true; do
  STATUS="$(kaggle datasets status "${KAGGLE_USERNAME}/${BATCH_SLUG}" 2>/dev/null || true)"
  echo "batch status: $STATUS"
  echo "$STATUS" | grep -qi "ready" && break
  if (( SECONDS > DEADLINE )); then
    echo "Timed out waiting for batch dataset"
    exit 1
  fi
  sleep 15
done

echo "==> Pushing Kaggle kernel (GPU T4 x2)"
# Prefer accelerator flag when available (CLI spelling: NvidiaTeslaT4)
if kaggle kernels push -h 2>&1 | grep -qi accelerator; then
  kaggle kernels push -p "$WORKSPACE/kaggle" --accelerator NvidiaTeslaT4
else
  kaggle kernels push -p "$WORKSPACE/kaggle"
fi

KERNEL_REF="${KAGGLE_USERNAME}/${KERNEL_SLUG}"
echo "==> Polling kernel status for $KERNEL_REF"
DEADLINE=$((SECONDS + 2400))
while true; do
  KSTATUS="$(kaggle kernels status "$KERNEL_REF" 2>/dev/null || true)"
  echo "$KSTATUS"
  if echo "$KSTATUS" | grep -qiE "complete|completed|success"; then
    break
  fi
  if echo "$KSTATUS" | grep -qiE "error|failed|cancelled"; then
    echo "Kernel failed"
    exit 1
  fi
  if (( SECONDS > DEADLINE )); then
    echo "Kernel timed out after 40 minutes"
    exit 1
  fi
  sleep 30
done

OUT_DIR="$WORKSPACE/.kaggle_output"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
echo "==> Downloading kernel output"
kaggle kernels output "$KERNEL_REF" -p "$OUT_DIR"

# Locate artifacts
MODEL_PT="$(find "$OUT_DIR" -name model.pt | head -n1)"
METRICS_JSON="$(find "$OUT_DIR" -name metrics.json | head -n1)"
CLASSES_TXT="$(find "$OUT_DIR" -name classes.txt | head -n1 || true)"
[[ -f "$MODEL_PT" && -f "$METRICS_JSON" ]] || { echo "Missing model.pt or metrics.json in kernel output"; exit 1; }

NEW_ACC="$(python3 - <<PY
import json
print(json.load(open("$METRICS_JSON"))["accuracy"])
PY
)"
echo "New accuracy: $NEW_ACC"

OLD_ACC="0"
if curl -fsS "$APP_URL/accuracy" -o /tmp/live_accuracy.json; then
  OLD_ACC="$(python3 - <<'PY'
import json
print(json.load(open("/tmp/live_accuracy.json")).get("accuracy", 0))
PY
)"
else
  echo "App unreachable — treating live accuracy as 0"
fi
echo "Live accuracy: $OLD_ACC"

python3 - <<PY
new=float("$NEW_ACC"); old=float("$OLD_ACC")
open("/tmp/deploy_gate","w").write("yes" if new > old else "no")
print(f"gate: new={new} old={old} deploy={'yes' if new > old else 'no'}")
PY

if [[ "$(cat /tmp/deploy_gate)" != "yes" ]]; then
  echo "model rejected"
  exit 0
fi

echo "==> Updating checkpoint dataset"
rm -rf "$CKPT_DIR"
mkdir -p "$CKPT_DIR"
cp -f "$MODEL_PT" "$CKPT_DIR/model.pt"
cp -f "$METRICS_JSON" "$CKPT_DIR/metrics.json"
cp -f "$WORKSPACE/train.txt" "$CKPT_DIR/train.txt"
cp -f "$WORKSPACE/test.txt" "$CKPT_DIR/test.txt"
[[ -n "$CLASSES_TXT" && -f "$CLASSES_TXT" ]] && cp -f "$CLASSES_TXT" "$CKPT_DIR/classes.txt"
echo "$BUILD_NUMBER" > "$CKPT_DIR/BUILD_NUMBER"
cat > "$CKPT_DIR/dataset-metadata.json" <<EOF
{
  "title": "FA23-BCS-116 Food101 Checkpoints",
  "id": "${KAGGLE_USERNAME}/${CKPT_SLUG}",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

if kaggle datasets status "${KAGGLE_USERNAME}/${CKPT_SLUG}" >/dev/null 2>&1; then
  kaggle datasets version -p "$CKPT_DIR" -m "checkpoint build ${BUILD_NUMBER}" --dir-mode zip
else
  kaggle datasets create -p "$CKPT_DIR" --dir-mode zip
fi

echo "==> Packaging app artifacts"
cp -f "$MODEL_PT" "$WORKSPACE/app/model.pt"
cp -f "$METRICS_JSON" "$WORKSPACE/app/metrics.json"
[[ -n "$CLASSES_TXT" && -f "$CLASSES_TXT" ]] && cp -f "$CLASSES_TXT" "$WORKSPACE/app/classes.txt"

echo "==> Docker login / build / push"
echo "${DOCKERHUB_TOKEN:?Set DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER:-habiiib}" --password-stdin
docker build -t "${IMAGE_NAME}:latest" -t "${IMAGE_NAME}:build-${BUILD_NUMBER}" "$WORKSPACE"
docker push "${IMAGE_NAME}:latest"
docker push "${IMAGE_NAME}:build-${BUILD_NUMBER}"

echo "==> Redeploying container on port ${HOST_PORT}"
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
docker run -d --restart always --name "$CONTAINER_NAME" -p "${HOST_PORT}:8000" "${IMAGE_NAME}:latest"

sleep 5
curl -fsS "$APP_URL/accuracy" || true
echo "model deployed"
