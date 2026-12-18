#!/usr/bin/env bash
# Run from any directory; SSD_REPO must refer to a checkout of HPML-GOAT-WS.
set -euo pipefail
: "${SSD_REPO:?Set SSD_REPO to repository root}"
# Specify a learned 8-entry policy after calibration; never treat this default as learned.
: "${OURS_F:?Set OURS_F to eight space-separated learned fan-outs, summing to 24}"
REFERENCE_F="${REFERENCE_F:-4 4 3 3 2 2 2 4}"
K="${K:-7}"; F="${F:-3}"; NUMSEQS="${NUMSEQS:-8}"; OUTPUT_LEN="${OUTPUT_LEN:-128}"; OFFSET="${OFFSET:-32}"; REPS="${REPS:-1}"
OUT="${OUT:-$(pwd)/gpu_comparison}"
read -r -a REF_LIST <<< "$REFERENCE_F"
read -r -a OUR_LIST <<< "$OURS_F"
if [[ "${#REF_LIST[@]}" -ne $((K+1)) || "${#OUR_LIST[@]}" -ne $((K+1)) ]]; then echo "Need K+1 entries in each policy" >&2; exit 2; fi
sum=0;for v in "${OUR_LIST[@]}"; do sum=$((sum+v));done
if [[ "$sum" -ne $(((K+1)*F)) ]]; then echo "OURS_F must sum to $(((K+1)*F))" >&2;exit 2; fi
mkdir -p "$OUT"
cd "$SSD_REPO/ssd/bench"
for ((i=1; i<=REPS; i++)); do
  # Alternate run order to reduce GPU warmup/session confounding.
  if (( i % 2 == 1 )); then policies=(reference ours); else policies=(ours reference); fi
  for policy in "${policies[@]}"; do
    if [[ "$policy" == "reference" ]]; then fl=("${REF_LIST[@]}"); else fl=("${OUR_LIST[@]}"); fi
    echo "Round $i: $policy F=[${fl[*]}]"
    python -O bench.py --qwen --size 32 --gpus 3 --spec --async \
      --k "$K" --f "$F" --b 1 --temp 0 --all \
      --numseqs "$NUMSEQS" --prompt_offset "$OFFSET" --output_len "$OUTPUT_LEN" \
      --flh "${fl[@]}" --flm "${fl[@]}" \
      --name "${policy}_r${i}" \
      --dump_outputs "$OUT/${policy}_r${i}.jsonl" \
      2>&1 | tee "$OUT/${policy}_r${i}.log"
  done
done
echo "Done. Open index.html and load reference_r1.jsonl + ours_r1.jsonl from $OUT"
