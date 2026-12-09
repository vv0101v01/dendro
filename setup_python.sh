#!/usr/bin/env bash
# 下載並安裝「最新穩定版」Python（3.15.2，2026-10-25 發布）
set -euo pipefail
cd "$(dirname "$0")"

VER=3.15.2
URL="https://www.python.org/ftp/python/${VER}/Python-${VER}.tgz"
SHA="f74e1db0abd651cd01e4e2a00201bd41866abe74869ab716f9bf33cbbaa0943"

mkdir -p downloads
if [ ! -f "downloads/Python-${VER}.tgz" ]; then
  echo "→ 下載 ${URL}"
  curl -fL -o "downloads/Python-${VER}.tgz" "$URL"
fi

echo "→ 校驗 sha256"
echo "${SHA}  downloads/Python-${VER}.tgz" | sha256sum -c -

# 方式 A（最快）：用 uv 安裝官方預編譯 CPython
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --quiet uv || pip install --quiet uv
fi
uv python install "${VER}" --default

# 專案用虛擬環境（若需要 sympy / pytest）
uv venv --python "${VER}" .venv || true
uv pip install --python .venv/bin/python sympy pytest || true

echo
echo "完成。可執行檔："
uv python find "${VER}"
"$(uv python find "${VER}")" -VV
