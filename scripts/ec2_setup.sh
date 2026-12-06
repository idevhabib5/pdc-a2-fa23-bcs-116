#!/usr/bin/env bash
# Run on the existing EC2 instance (Amazon Linux) to ensure Docker, Kaggle CLI, and Jenkins helpers.
set -euo pipefail

sudo dnf update -y || sudo yum update -y
# Docker
if ! command -v docker >/dev/null 2>&1; then
  sudo dnf install -y docker || sudo yum install -y docker
  sudo systemctl enable --now docker
  sudo usermod -aG docker ec2-user || true
  sudo usermod -aG docker jenkins || true
fi

# Python pip + kaggle
sudo dnf install -y python3-pip git || sudo yum install -y python3-pip git
sudo pip3 install -U kaggle || pip3 install -U --user kaggle

# Jenkins should already be installed; ensure it is running
sudo systemctl enable jenkins || true
sudo systemctl start jenkins || true
sudo systemctl status jenkins --no-pager || true

echo "EC2 helpers installed. Configure Jenkins credentials next."
echo "Open ports 22, 8080, 8000 in the security group."
