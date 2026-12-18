#!/usr/bin/env python3
"""Read-only compatibility check for the policy viewer runner.

This filename is retained so old instructions fail safely. It never patches files.
Use --require-runner to return nonzero when paired-output prerequisites are absent.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str
    required: bool = True


def read_required(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise SystemExit(f"Not an SSD repository checkout: missing {path}") from error


def inspect(repo: Path) -> list[Check]:
    bench = read_required(repo / "ssd" / "bench" / "bench.py")
    helpers = read_required(repo / "ssd" / "bench" / "bench_helpers.py")
    model_runner = read_required(repo / "ssd" / "ssd" / "engine" / "model_runner.py")

    dump_argument = "--dump_outputs" in bench
    dump_writer = "output_ids" in bench and "dump_outputs" in bench
    offset_signature = "prompt_offset: int" in helpers
    offset_forwarded = (
        "prompt_offset=args.prompt_offset" in helpers or
        ("prompt_offset = getattr(args" in helpers and
         "prompt_offset=prompt_offset" in helpers)
    )
    allocation_length = "len(self.config.fan_out_list)" in model_runner
    allocation_sum = "sum(self.config.fan_out_list)" in model_runner

    return [
        Check(
            "non-uniform allocation validation",
            allocation_length and allocation_sum,
            "model_runner validates K+1 entries and derives MQ_LEN from their sum",
        ),
        Check(
            "paired output export",
            dump_argument and dump_writer,
            "bench.py must accept --dump_outputs and write output_ids JSONL",
        ),
        Check(
            "prompt offset wiring",
            offset_signature and offset_forwarded,
            "bench_helpers.py must pass args.prompt_offset into dataset loaders",
        ),
        Check(
            "strict dataset fallback guard",
            "strict_dataset" in bench and "strict_dataset" in helpers,
            "optional upstream support; run_gpu_pair.sh also preflights files and rejects fallback logs",
            required=False,
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect SSD policy-viewer integration without modifying the checkout."
    )
    parser.add_argument("repo_root", type=Path, help="checkout containing ssd/bench/bench.py")
    parser.add_argument(
        "--require-runner",
        action="store_true",
        help="fail if prerequisites used by run_gpu_pair.sh are missing",
    )
    args = parser.parse_args()
    repo = args.repo_root.expanduser().resolve()
    checks = inspect(repo)

    print(f"Policy viewer compatibility check: {repo}")
    for check in checks:
        status = "PASS" if check.passed else ("INFO" if not check.required else "FAIL")
        print(f"[{status}] {check.name}: {check.detail}")
    print("No files were modified.")

    if args.require_runner and any(check.required and not check.passed for check in checks):
        print("Runner prerequisites are missing; refusing to start a GPU comparison.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
