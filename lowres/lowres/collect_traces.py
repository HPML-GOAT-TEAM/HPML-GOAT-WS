"""[GPU, Colab] Teacher-force the draft over prompt + target output and record, per output position:

  rank[t]  rank of the target's token t in the draft's next-token distribution (0 = draft argmax)
  topp[t]  the draft's top-K probabilities, sorted (for confidence-based fan-out)

At temperature 0 this is all the round simulator needs: an SD/SSD round accepts while rank == 0,
and the bonus token is a cache hit iff its rank falls in the fan-out window (see sim.py).
The draft's context up to the first rejection is always a prefix of the target's greedy output,
so teacher forcing reproduces the logits the engine's draft sees.

  python -m lowres.collect_traces --draft meta-llama/Llama-3.2-1B-Instruct \
      --targets /content/out/targets_llama.jsonl --out /content/out/traces_llama.npz
"""
import argparse
import json
import time

import numpy as np

TOPK = 32


def rank_and_topp(logits, targets, topk: int = TOPK):
    """logits [T, V] (any float dtype), targets [T] -> (rank [T] int32, topp [T, topk] float16).
    Rank counts tokens with strictly higher logit, so ties resolve in the target's favour."""
    import torch
    logits = logits.float()
    tgt = logits.gather(1, targets[:, None])
    rank = (logits > tgt).sum(1).to(torch.int32)
    topp = torch.softmax(logits, -1).topk(topk, -1).values.to(torch.float16)
    return rank.cpu().numpy(), topp.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--draft", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM

    rows = [json.loads(l) for l in open(a.targets)]
    model = AutoModelForCausalLM.from_pretrained(a.draft, torch_dtype=torch.bfloat16).cuda().eval()
    T = len(rows[0]["output_ids"])
    ranks = np.zeros((len(rows), T), np.int32)
    topp = np.zeros((len(rows), T, TOPK), np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for i, r in enumerate(rows):
            P = len(r["prompt_ids"])
            ids = torch.tensor([r["prompt_ids"] + r["output_ids"]], device="cuda")
            logits = model(ids).logits[0, P - 1:P - 1 + T]  # position P-1+t predicts output token t
            ranks[i], topp[i] = rank_and_topp(logits, ids[0, P:P + T])
            if i % 64 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(a.out, ranks=ranks, topp=topp,
                        dataset=np.array([r["dataset"] for r in rows]),
                        prompt_len=np.array([len(r["prompt_ids"]) for r in rows]),
                        draft=a.draft, targets=a.targets)
    print(f"wrote {a.out}; draft argmax == target on {(ranks == 0).mean():.3f} of positions")


if __name__ == "__main__":
    main()
