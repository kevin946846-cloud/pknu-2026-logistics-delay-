#!/usr/bin/env bash
# 원본 Olist 공개 데이터 받기 (scripts/13_external_validation.py 용, 최초 1회)
# 출처: Brazilian E-Commerce Public Dataset by Olist — https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
# 라이선스: CC BY-NC-SA 4.0 (비상업적 이용, 출처 표시)
#
# 방법 1 (권장): Kaggle CLI
#   kaggle datasets download -d olistbr/brazilian-ecommerce -p data/external/olist --unzip
# 방법 2: Kaggle 계정이 없을 때 — 원본을 그대로 올려 둔 GitHub 미러 (13 실행 시 대회 데이터와 100% 일치 검증)
set -euo pipefail
DEST="data/external/olist"
mkdir -p "$DEST"
if command -v kaggle >/dev/null 2>&1; then
  kaggle datasets download -d olistbr/brazilian-ecommerce -p "$DEST" --unzip
else
  TMP="$(mktemp -d)"
  git clone --depth 1 https://github.com/spdrio/Brazilian-E-Commerce-Public-Dataset-by-Olist "$TMP/olist"
  cp "$TMP"/olist/files/*.csv "$DEST"/
  rm -rf "$TMP"
fi
ls -la "$DEST"
