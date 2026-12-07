#!/bin/bash
# Fine-tune PenGPT-Chinese 5.2M on STUST traditional handwriting, told by the MOE-first glyph table.
# usage: scripts/train_stust.sh RUN_NAME [extra `pengpt.py train` flags...]      run on the GPU machine
#
# Needs: scripts/fetch_third_party.sh, data/hand/stust.hand.parquet (handwrite-tc stust convert),
# data/glyph/glyph_moe.hand.parquet and data/glyph/no-skeleton.txt (handwrite-tc glyphs). Characters without a
# skeleton are left out: the model is told characters by skeleton alone (text_drop 1), so it learns nothing from them.
# --no-compile: torch.compile (Triton) needs a C compiler.
# Writes out/RUN_NAME/best.pt (lowest test loss); copy it to models/ to write with it.
set -e
export PYTHONUNBUFFERED=1       # progress shows up in a nohup log as it happens
name=$1; shift
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$R/out/$name"
cd "$R/third_party/PenGPT-Chinese/pengpt"
exec python pengpt.py train \
  --init ../weights/pengpt-chinese-5.2M.pt \
  --dataset "$R/data/hand/stust.hand.parquet" \
  --glyph_file "$R/data/glyph/glyph_moe.hand.parquet" \
  --exclude "$R/data/glyph/no-skeleton.txt" \
  --steps 30000 --batch_size 128 --warmup 200 --no-compile \
  --learning_rate 2e-3 --embedding_lr 2e-3 --matrix_lr 0.012 \
  --eval_every 2000 --sample_every 10000 --print_every 200 \
  --showcase '門 學 體 龍|讓 國 書 寫' --showcase_source '' \
  --out_dir "$R/out/$name" "$@"
