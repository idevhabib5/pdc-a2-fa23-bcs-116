"""Generate FA23-BCS-116.pdf report (skeleton with required section headings)."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Preformatted

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "FA23-BCS-116.pdf"


def main() -> None:
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], spaceAfter=12)
    h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], spaceBefore=14, spaceAfter=8)
    body = ParagraphStyle("BodyCustom", parent=styles["BodyText"], leading=14, spaceAfter=8)

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, title="FA23-BCS-116 Assignment 2")
    story = []
    story.append(Paragraph("FA23-BCS-116 — CSC334 Assignment 2 Report", h1))
    story.append(Paragraph("Student: HABIB UR REHMAN (FA23-BCS-116)", body))
    story.append(Paragraph("GitHub: https://github.com/idevhabib5/pdc-a2-fa23-bcs-116", body))
    story.append(Paragraph("Docker Hub: pdc/fa23-bcs-116-food101", body))
    story.append(Paragraph("Jenkins: http://13.211.87.246:8080 &nbsp;&nbsp; App: http://13.211.87.246:8000", body))

    story.append(Paragraph("Architecture", h2))
    story.append(
        Paragraph(
            "Food-101 IDs live in GitHub; images stay on Kaggle (dansbecker/food-101). "
            "ResNet-50 is fine-tuned on 2× NVIDIA T4 GPUs via a Kaggle kernel. "
            "Artifacts (model.pt, metrics.json) are packaged into a FastAPI Docker image "
            "published to Docker Hub and served on EC2 port 8000. Jenkins receives a GitHub "
            "webhook when data/batch_XX.csv is pushed, uploads the batch, retrains on Kaggle, "
            "compares accuracy to GET /accuracy, then prints model deployed or model rejected.",
            body,
        )
    )
    story.append(
        Preformatted(
            "GitHub push -> Jenkins webhook -> Kaggle train (T4x2)\n"
            "  -> download model.pt/metrics.json -> accuracy gate\n"
            "    -> docker build/push + container replace OR reject",
            styles["Code"],
        )
    )
    story.append(Paragraph("(Replace this box with your architecture diagram screenshot.)", body))

    story.append(Paragraph("Jenkins", h2))
    story.append(
        Paragraph(
            "Freestyle job food101 uses SCM https://github.com/idevhabib5/pdc-a2-fa23-bcs-116.git, "
            "GitHub hook trigger for GITScm polling, webhook "
            "http://13.211.87.246:8080/github-webhook/, and Execute shell from jenkins/build.sh. "
            "Kaggle and Docker Hub secrets are Jenkins Credentials. Authorization: logged-in users "
            "can do anything with Allow anonymous read access enabled.",
            body,
        )
    )
    story.append(Paragraph("(Insert screenshots: SCM, trigger, build steps, credentials.)", body))

    story.append(Paragraph("Dockerfile", h2))
    story.append(
        Paragraph(
            "Root Dockerfile uses python:3.11-slim-bookworm, CPU PyTorch wheels, FastAPI/Uvicorn, "
            "copies app/ (model.pt + metrics.json), exposes 8000. "
            "kaggle/kernel-metadata.json enables GPU + internet and attaches Food-101, batch, "
            "and checkpoint datasets for T4×2 training.",
            body,
        )
    )
    story.append(Paragraph("(Insert Dockerfile and kernel-metadata.json screenshots.)", body))

    story.append(Paragraph("Console log", h2))
    story.append(
        Paragraph(
            "(Paste / screenshot one complete Jenkins build console ending with "
            "model deployed or model rejected.)",
            body,
        )
    )

    story.append(Paragraph("Speedup", h2))
    story.append(
        Paragraph(
            "First training: 15–20 epochs on full train.txt with 2 GPUs (target 30–90 minutes). "
            "Retrain: 5 epochs on new batch + 30,000 random train.txt images (~10–15 minutes). "
            "kaggle/train.py also times one epoch on 1 GPU vs 2 GPUs and writes speedup.json.",
            body,
        )
    )
    story.append(Paragraph("(Insert Kaggle timing screenshots for first run vs retrain and 1 vs 2 GPUs.)", body))

    story.append(Spacer(1, 0.3 * inch))
    story.append(
        Paragraph(
            "Note: After training completes, update this PDF with real screenshots (at least 8) "
            "before portal submission.",
            body,
        )
    )

    doc.build(story)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
