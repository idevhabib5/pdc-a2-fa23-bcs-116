# pdc-a2-fa23-bcs-116

CSC334 Parallel and Distributed Computing — Assignment 2 (Fall 2026)

**Student:** FA23-BCS-116 — HABIB UR REHMAN

Food-101 image classifier with multi-GPU Kaggle training (2× NVIDIA T4), FastAPI serving, Docker Hub publishing, EC2 deployment, and Jenkins automated retrain/redeploy.

## Repository layout

```text
config/FA23-BCS-116.json   # instructor split config
split.py                   # exact Appendix A splitter
train.txt / test.txt       # stratified 70/20 split (IDs only)
data/                      # retraining batch CSVs (image_id,label)
kaggle/train.py            # Kaggle GPU training script
kaggle/kernel-metadata.json
app/                       # FastAPI service
Dockerfile
jenkins/build.sh           # Freestyle job Execute shell script
```

## API

- `GET /accuracy` → `{accuracy, model_version, trained_on_batch, gpus, train_minutes, student_id}`
- `POST /predict` (multipart field `image`) → `{label, confidence}`

Live app (EC2): `http://13.211.87.246:8000`

## Docker

```bash
docker build -t habiiib/fa23-bcs-116-food101:latest .
docker push habiiib/fa23-bcs-116-food101:latest
docker run -d --restart always --name food101 -p 8000:8000 habiiib/fa23-bcs-116-food101:latest
```

Docker Hub image: `habiiib/fa23-bcs-116-food101` (`:latest` and `:build-N`).

## Kaggle training

1. Put Kaggle API credentials in `~/.kaggle/kaggle.json` (never commit).
2. Export `KAGGLE_USERNAME` and run `scripts/prepare_kaggle_datasets.sh`.
3. Push kernel: `kaggle kernels push -p kaggle/` (GPU T4 ×2, internet on).
4. Download artifacts: `kaggle kernels output <user>/fa23-bcs-116-food101-train -p .kaggle_output`
5. Copy `model.pt` + `metrics.json` into `app/` and rebuild the image.

Images always stay on the `dansbecker/food-101` dataset — only IDs are stored in this repo.

## Jenkins (EC2 `13.211.87.246:8080`)

Freestyle project:

- SCM: this GitHub repo
- Build trigger: GitHub hook trigger for GITScm polling
- Webhook: `http://13.211.87.246:8080/github-webhook/`
- Build step: Execute shell → contents of `jenkins/build.sh`
- Credentials: Kaggle API + Docker Hub token (Jenkins Credentials)
- Authorization: Logged-in users can do anything + Allow anonymous read access

Pipeline behavior on `data/batch_XX.csv` push:

1. Upload batch to private Kaggle dataset
2. Run Kaggle retrain kernel
3. Compare new accuracy to live `/accuracy`
4. Print `model deployed` or `model rejected`

## Local split generation

```bash
python scripts/generate_splits.py
# or, with a local food-101 folder containing meta/:
python split.py config/FA23-BCS-116.json /path/to/food-101 .
```

## Grading notes

- GitHub repo: `pdc-a2-fa23-bcs-116`
- Docker Hub: `pdc/fa23-bcs-116-food101` (`:latest` and `:build-N`)
- Collaborator: `qasimalik@gmail.com`
