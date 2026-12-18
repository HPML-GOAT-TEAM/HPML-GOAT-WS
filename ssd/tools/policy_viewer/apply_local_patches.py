"""One-time, guarded edits for alternative-fanout-strategy (does NOT access GitHub).

Use on a clean checkout. Back up/commit your local changes before executing.
"""
from pathlib import Path
import argparse


def replace_once(path: Path, old: str, new: str):
    source = path.read_text()
    if new in source:
        print(f"Already applied: {path}")
        return
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected source for {path}; patch not applied (matches={source.count(old)})")
    path.write_text(source.replace(old, new))
    print(f"Updated: {path}")


def patch(repo: Path):
    cfg = repo / "ssd" / "ssd" / "config.py"
    bench = repo / "ssd" / "bench" / "bench.py"
    helpers = repo / "ssd" / "bench" / "bench_helpers.py"
    replace_once(cfg,
        """                if self.fan_out_list is None: \n                    self.fan_out_list = [self.async_fan_out] * (self.speculate_k + 1)\n                    self.MQ_LEN = sum(self.fan_out_list)\n                if self.fan_out_list_miss is None:""",
        """                if self.fan_out_list is None: \n                    self.fan_out_list = [self.async_fan_out] * (self.speculate_k + 1)\n                assert len(self.fan_out_list) == self.speculate_k + 1\n                assert all(isinstance(x, int) and x >= 0 for x in self.fan_out_list)\n                self.MQ_LEN = sum(self.fan_out_list)\n                assert self.MQ_LEN > 0\n                if self.fan_out_list_miss is None:""")
    # `--prompt_offset` exists in the parser on this branch but is not wired through.
    replace_once(helpers,
        """def load_dataset_token_ids(
    dataset_name: str,
    model_path: str,
    num_prompts: int,
    input_len: int,
    use_chat_template: bool = False,
)""",
        """def load_dataset_token_ids(
    dataset_name: str,
    model_path: str,
    num_prompts: int,
    input_len: int,
    use_chat_template: bool = False,
    prompt_offset: int = 0,
)""")
    replace_once(helpers,
        """            for _, line in enumerate(f):
                if len(prompts) >= num_prompts:""",
        """            for row_idx, line in enumerate(f):
                if row_idx < prompt_offset:
                    continue
                if len(prompts) >= num_prompts:""")
    replace_once(helpers,
        """def load_all_dataset_token_ids(
    model_path: str,
    num_prompts_per_dataset: int,
    input_len: int,
    use_chat_template: bool = False,
)""",
        """def load_all_dataset_token_ids(
    model_path: str,
    num_prompts_per_dataset: int,
    input_len: int,
    use_chat_template: bool = False,
    prompt_offset: int = 0,
)""")
    replace_once(helpers,
        """            dataset_name, model_path, num_prompts_per_dataset, input_len,
            use_chat_template=use_chat_template)""",
        """            dataset_name, model_path, num_prompts_per_dataset, input_len,
            use_chat_template=use_chat_template, prompt_offset=prompt_offset)""")
    replace_once(helpers,
        """        token_ids = load_all_dataset_token_ids(
            model_path, args.numseqs, args.input_len,
            use_chat_template=use_chat_template)""",
        """        token_ids = load_all_dataset_token_ids(
            model_path, args.numseqs, args.input_len,
            use_chat_template=use_chat_template, prompt_offset=args.prompt_offset)""")
    replace_once(helpers,
        """    dataset_prompts = load_dataset_token_ids(
        dataset_name, model_path, args.numseqs, args.input_len,
        use_chat_template=use_chat_template)""",
        """    dataset_prompts = load_dataset_token_ids(
        dataset_name, model_path, args.numseqs, args.input_len,
        use_chat_template=use_chat_template, prompt_offset=args.prompt_offset)""")
    replace_once(bench,
        '    parser.add_argument("--chat_template", action="store_true", help="Wrap dataset prompts in chat template before tokenizing")',
        '    parser.add_argument("--chat_template", action="store_true", help="Wrap dataset prompts in chat template before tokenizing")\n    parser.add_argument("--dump_outputs", type=str, default=None, help="Write prompt/output token ids as JSONL for policy viewer")')
    replace_once(bench,
        '            outputs, total_time, metrics = run_benchmark(args, llm, prompts, cur_sampling_params)\n\n            total_tokens =',
        '''            outputs, total_time, metrics = run_benchmark(args, llm, prompts, cur_sampling_params)

            if args.dump_outputs:
                path = args.dump_outputs
                if len(sweep_configs) > 1:
                    root, ext = os.path.splitext(path)
                    path = f"{root}_sweep{si}{ext or '.jsonl'}"
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                dump_tokenizer = AutoTokenizer.from_pretrained(model_path)
                with open(path, 'w') as fh:
                    for prompt_index, (prompt, output) in enumerate(zip(prompts, outputs)):
                        prompt_ids = (list(prompt) if isinstance(prompt, list)
                                      else dump_tokenizer.encode(prompt, add_special_tokens=False))
                        fh.write(json.dumps({
                            'prompt_index': prompt_index,
                            'prompt_ids': prompt_ids,
                            'output_ids': output['token_ids'],
                            'text': output['text'],
                            'policy': cur_run_name,
                            'dataset': args.agent or ('all' if args.all else 'single'),
                        }) + '\\n')
                print(f"Wrote output JSONL: {path}", flush=True)

            total_tokens =''')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_root", type=Path, help="Path containing ssd/bench/bench.py")
    args = parser.parse_args()
    patch(args.repo_root.resolve())
