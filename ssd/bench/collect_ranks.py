"""[GPU] Draft rank of every target output token, for suffix_replay.py. Rank 0 = the draft's argmax.

  python collect_ranks.py --draft Qwen/Qwen3-0.6B --targets a.jsonl b.jsonl --out DIR
Writes DIR/targets.jsonl (all inputs joined) and DIR/ranks.npz ("ranks" [N, T]). One GPU is enough.
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--draft", required=True, help="HF id or local snapshot of the SSD draft model")
    p.add_argument("--targets", nargs="+", required=True, help="files from bench.py --dump_outputs")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for f in a.targets for l in open(f)]
    model = AutoModelForCausalLM.from_pretrained(a.draft, torch_dtype=torch.bfloat16).cuda().eval()
    T = len(rows[0]["output_ids"])
    ranks = np.zeros((len(rows), T), np.int32)
    with torch.inference_mode():
        for i, r in enumerate(rows):
            out = r["output_ids"]
            assert len(out) == T, f"row {i}: {len(out)} output tokens, expected {T}"
            ids = torch.tensor([r["prompt_ids"] + out], device="cuda")
            logits = model(ids, logits_to_keep=T + 1).logits[0, :T].float()  # row t predicts output token t
            tgt = logits.gather(1, ids[0, -T:, None])
            ranks[i] = (logits > tgt).sum(1).cpu().numpy()
            if i % 20 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    with open(os.path.join(a.out, "targets.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    np.savez_compressed(os.path.join(a.out, "ranks.npz"), ranks=ranks)
    print(f"draft argmax == target on {(ranks == 0).mean():.3f} of {ranks.size} tokens")


if __name__ == "__main__":
    main()
