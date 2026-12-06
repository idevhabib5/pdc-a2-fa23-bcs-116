#!/usr/bin/env bash
# Run as root/ec2-user WITH SUDO on 13.211.87.246 (t3.micro is too small; prefer >= t3.medium 4GB).
set -euo pipefail

# Swap so Docker+Jenkins can coexist on small instances
if [[ ! -f /swapfile ]]; then
  fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q swapfile /etc/fstab || echo '/swapfile swap swap defaults 0 0' >> /etc/fstab
fi

dnf install -y docker git python3-pip java-17-amazon-corretto || yum install -y docker git python3-pip
systemctl enable --now docker
usermod -aG docker ec2-user || true
usermod -aG docker jenkins || true

pip3 install -U kaggle
mkdir -p /var/lib/jenkins/.kaggle
chown -R jenkins:jenkins /var/lib/jenkins/.kaggle

# Open locally used ports via firewalld if present (SG still required)
firewall-cmd --permanent --add-port=8080/tcp --add-port=8000/tcp 2>/dev/null || true
firewall-cmd --reload 2>/dev/null || true

systemctl restart jenkins || true
echo "Bootstrap complete. Put kaggle.json in /var/lib/jenkins/.kaggle/ and docker login as jenkins."
