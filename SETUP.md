# Remaining setup (secrets / host access)

Local project code, splits, Jenkins job `food101`, and anonymous read are ready.
Complete these steps once credentials are available.

## 1) GitHub

Authorize device login (or `gh auth login`), then:

```bash
gh repo create idevhabib5/pdc-a2-fa23-bcs-116 --public --source=. --remote=origin --push
gh api -X PUT repos/idevhabib5/pdc-a2-fa23-bcs-116/collaborators/qasimalik@gmail.com
```

Add webhook: `http://13.211.87.246:8080/github-webhook/` (content type `application/json`, events: push).

## 2) Kaggle

Place API token at `~/.kaggle/kaggle.json`, export `KAGGLE_USERNAME`, then:

```bash
bash scripts/prepare_kaggle_datasets.sh
# patch username into metadata first if needed
sed -i "s/KAGGLE_USERNAME/$KAGGLE_USERNAME/g" kaggle/kernel-metadata.json
kaggle kernels push -p kaggle/
# wait ~1 hour for first T4x2 training, then:
kaggle kernels output $KAGGLE_USERNAME/fa23-bcs-116-food101-train -p .kaggle_output
cp .kaggle_output/model.pt .kaggle_output/metrics.json app/
```

Also copy `kaggle.json` to Jenkins home: `/var/lib/jenkins/.kaggle/kaggle.json`.

## 3) EC2 bootstrap (needs SSH / sudo as ec2-user)

Current instance is ~1 GB RAM without Docker. Assignment needs ≥4 GB with Jenkins+app.

```bash
# after SSH:
sudo bash scripts/ec2_bootstrap_as_root.sh
# strongly recommended: resize instance type to t3.medium (or larger) in AWS console
```

Open security group ports: **22, 8080, 8000**.

## 4) Docker Hub

```bash
echo "$DOCKERHUB_TOKEN" | docker login -u pdc --password-stdin
docker build -t pdc/fa23-bcs-116-food101:latest .
docker push pdc/fa23-bcs-116-food101:latest
docker push pdc/fa23-bcs-116-food101:build-1
docker run -d --restart always --name food101 -p 8000:8000 pdc/fa23-bcs-116-food101:latest
curl http://13.211.87.246:8000/accuracy
```

In Jenkins job `food101`, inject env vars / credentials:

- `KAGGLE_USERNAME`, `KAGGLE_KEY`
- `DOCKERHUB_USER=pdc`, `DOCKERHUB_TOKEN`
- `APP_URL=http://127.0.0.1:8000`

## 5) Pipeline self-test

```bash
python scripts/make_selftest_batch.py
git add data/batch_01.csv
git commit -m "Add self-test batch_01"
git push
# watch http://13.211.87.246:8080/job/food101/
```

## 6) Report

Update `FA23-BCS-116.pdf` with ≥8 real screenshots (Architecture, Jenkins, Dockerfile, Console log, Speedup).
