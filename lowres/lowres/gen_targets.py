"""[GPU, Colab] Greedy target continuations for the bench prompts, as the engine produces them.

Same protocol as `bench.py --all --temp 0 --output_len 512`: raw-text prompt ids, greedy,
ignore_eos, exactly 512 new tokens. Writes one JSONL row per prompt:
{"dataset", "idx", "prompt_ids", "output_ids"}.

  python -m lowres.gen_targets --model Qwen/Qwen3-32B --out /content/out/targets_qwen.jsonl
  # 70B in bf16 on one 80 GB GPU: offload part of the weights to host RAM (needs a high-RAM VM)
  python -m lowres.gen_targets --model meta-llama/Llama-3.1-70B-Instruct --cpu_offload_gb 75 ...
"""
import argparse
import json
import os
import time

from lowres.prompts import bench_prompts, train_prompts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=128, help="prompts per dataset (paper: 128)")
    p.add_argument("--split", choices=["bench", "train"], default="bench",
                   help="train: distillation prompts, disjoint from the bench prompts (prompts.train_prompts)")
    p.add_argument("--output_len", type=int, default=512)
    p.add_argument("--max_model_len", type=int, default=4096)  # engine default
    p.add_argument("--gpu_mem", type=float, default=0.92)
    p.add_argument("--cpu_offload_gb", type=float, default=0)
    p.add_argument("--quantization", default=None, help="e.g. fp8_per_tensor; changes the greedy path, say so in results")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--dtype", default="bfloat16", help="float16 for AWQ checkpoints if vLLM rejects bf16")
    a = p.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(a.model, dtype=a.dtype, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, cpu_offload_gb=a.cpu_offload_gb,
              quantization=a.quantization, enable_prefix_caching=False)  # radix cache off, as in the paper
    rows = (bench_prompts if a.split == "bench" else train_prompts)(llm.get_tokenizer(), a.n)
    room = a.max_model_len - a.output_len
    long = [r for r in rows if len(r["prompt_ids"]) > room]
    assert not long, f"{len(long)} prompts exceed max_model_len - output_len; raise --max_model_len"

    sp = SamplingParams(temperature=0.0, max_tokens=a.output_len, ignore_eos=True)
    t0 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in rows], sp)
    print(f"generated {len(outs)} x {a.output_len} tokens in {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            ids = list(o.outputs[0].token_ids)
            assert len(ids) == a.output_len, (r["dataset"], r["idx"], len(ids))
            f.write(json.dumps({**r, "output_ids": ids}) + "\n")
    meta = {"model": a.model, "split": a.split, "dtype": a.dtype, "quantization": a.quantization, "cpu_offload_gb": a.cpu_offload_gb, "n": len(rows)}
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
