#!/bin/bash
# Fetch what the package needs from outside, at pinned commits; every step is skipped when already done.
# usage: scripts/fetch_third_party.sh
#
# Makes: third_party/PenGPT-Chinese (pengpt-zh.patch and patches/finetune.patch applied, released weights in
# weights/), third_party/graphics.txt (Make Me a Hanzi) and third_party/hand.pt (PenGPT's English handwriting model).
# Data and the fine-tuned model: see README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD

PENGPT_CHINESE=https://github.com/AllenReder/PenGPT-Chinese
PENGPT_CHINESE_COMMIT=3301a43bbdb733d6afcf4a3d29294de259289cb7
MMAH_COMMIT=bddc96d41bef78427ed0e034e9f7e31d71fd1b92
HAND=https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/hand.pt
HAND_SHA256=b63ab502931cd0fde18d4086b8df627abc20c222186953c0576aabc7b8e63082

mkdir -p third_party
if [ ! -d third_party/PenGPT-Chinese/.git ]; then
    git init -q third_party/PenGPT-Chinese
    git -C third_party/PenGPT-Chinese fetch -q --depth 1 "$PENGPT_CHINESE" "$PENGPT_CHINESE_COMMIT"
    git -C third_party/PenGPT-Chinese checkout -q FETCH_HEAD
fi
# PenGPT-Chinese's own setup: clones greydanus/pengpt at its pinned commit, applies pengpt-zh.patch, downloads weights
(cd third_party/PenGPT-Chinese && bash setup.sh weights)
pengpt=third_party/PenGPT-Chinese/pengpt
git -C "$pengpt" apply --reverse --check "$ROOT/patches/finetune.patch" 2>/dev/null ||
    git -C "$pengpt" apply "$ROOT/patches/finetune.patch"

[ -f third_party/graphics.txt ] ||
    curl -fsSL -o third_party/graphics.txt \
        "https://raw.githubusercontent.com/skishore/makemeahanzi/$MMAH_COMMIT/graphics.txt"

if [ ! -f third_party/hand.pt ]; then
    curl -fsSL -o third_party/hand.pt.part "$HAND"
    echo "$HAND_SHA256  third_party/hand.pt.part" | sha256sum -c --quiet
    mv third_party/hand.pt.part third_party/hand.pt
fi
echo "done"
