import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
from random import randint
from typing import List, Optional, Tuple
from transformers import AutoTokenizer
try:
    from ssd.paths import DATASET_PATHS, HF_CACHE_DIR, EAGLE3_SPECFORGE_70B, EAGLE3_YUHUILI_8B, EAGLE3_QWEN_32B
except ImportError:
    from bench_paths import DATASET_PATHS, HF_CACHE_DIR, EAGLE3_SPECFORGE_70B, EAGLE3_YUHUILI_8B, EAGLE3_QWEN_32B


def _get_snapshot_path(base_path: str) -> str:
    """Resolve a model directory to an actual snapshot directory containing config.json.

    Accepts either:
    - a snapshot directory itself (contains config.json)
    - a "snapshots" parent dir (will pick the first child)
    - a base dir containing subdirs with config.json
    """
    if os.path.isdir(base_path):
        # Already a snapshot
        if os.path.exists(os.path.join(base_path, "config.json")):
            return base_path

        # Look for huggingface-style snapshots dir
        snapshots_dir = os.path.join(base_path, "snapshots")
        if os.path.isdir(snapshots_dir):
            for item in os.listdir(snapshots_dir):
                item_path = os.path.join(snapshots_dir, item)
                if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "config.json")):
                    return item_path

        # Otherwise, try direct children
        for item in os.listdir(base_path):
            item_path = os.path.join(base_path, item)
            if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "config.json")):
                return item_path

    raise FileNotFoundError(
        f"No snapshot (config.json) found under {base_path}")


def _get_draft_model_path(args, cache_dir: str) -> str:
    """Get draft model path based on size or explicit directory."""
    if args.draft is not None and os.path.isdir(args.draft):
        return args.draft
    
    # Handle EAGLE auto-selection
    if getattr(args, "eagle", False):
        if args.llama:
            if args.size == "8":
                return EAGLE3_YUHUILI_8B
            elif args.size == "70":
                return EAGLE3_SPECFORGE_70B
            else:
                raise ValueError(f"EAGLE draft not available for Llama size {args.size}")
        else:
            if args.size == "32":
                return EAGLE3_QWEN_32B
            else:
                raise ValueError(f"EAGLE draft not available for Qwen size {args.size}")

    if args.llama:
        draft_size_to_model = {
            "1": "Llama-3.2-1B-Instruct",
            "3": "Llama-3.2-3B-Instruct",
            "8": "Llama-3.1-8B-Instruct",
            "70": "Llama-3.1-70B-Instruct",
        }
        if args.draft not in draft_size_to_model:
            raise ValueError(
                f"Draft size {args.draft} not available for Llama models. Available sizes: {list(draft_size_to_model.keys())}"
            )
        draft_model_name = draft_size_to_model[args.draft]
        return os.path.join(cache_dir, f"models--meta-llama--{draft_model_name}")
    else:
        draft_size_to_model = {
            "0.6": "Qwen3-0.6B",
            "1": "Llama-3.2-1B-Instruct",
        }
        if args.draft not in draft_size_to_model:
            raise ValueError(
                f"Draft size {args.draft} not available for Qwen models. Available sizes: {list(draft_size_to_model.keys())}"
            )
        draft_model_name = draft_size_to_model[args.draft]
        if args.draft == "1":
            return os.path.join(cache_dir, f"models--meta-llama--{draft_model_name}")
        else:
            return os.path.join(cache_dir, f"models--Qwen--{draft_model_name}")


def get_model_paths(args, cache_dir: str = HF_CACHE_DIR) -> Tuple[str, str, Optional[str]]:
    """Resolve model and draft paths (pointing to snapshot dirs with config.json)."""
    if args.llama:
        size_to_model = {
            "1": "Llama-3.2-1B-Instruct",
            "3": "Llama-3.2-3B-Instruct",
            "8": "Llama-3.1-8B-Instruct",
            "70": "Llama-3.3-70B-Instruct" if getattr(args, "eagle", False) else "Llama-3.1-70B-Instruct",
        }
        if args.size not in size_to_model:
            raise ValueError(
                f"Size {args.size} not available for Llama models. Available sizes: {list(size_to_model.keys())}"
            )
        model_name = size_to_model[args.size]
        model_base = os.path.join(
            cache_dir, f"models--meta-llama--{model_name}")
        default_draft_base = os.path.join(
            cache_dir, "models--meta-llama--Llama-3.2-1B-Instruct")
    else:
        size_to_model = {
            "0.6": "Qwen3-0.6B",
            "1.7": "Qwen3-1.7B",
            "4": "Qwen3-4B",
            "8": "Qwen3-8B",
            "14": "Qwen3-14B",
            "32": "Qwen3-32B",
        }
        if args.size not in size_to_model:
            raise ValueError(
                f"Size {args.size} not available for Qwen models. Available sizes: {list(size_to_model.keys())}"
            )
        model_name = size_to_model[args.size]
        model_base = os.path.join(cache_dir, f"models--Qwen--{model_name}")
        default_draft_base = os.path.join(
            cache_dir, "models--Qwen--Qwen3-0.6B")

    model_path = _get_snapshot_path(model_base)

    # Always resolve a draft path so callers can pass it through unchanged
    if getattr(args, "eagle", False) or getattr(args, "draft", None):
         draft_base = _get_draft_model_path(args, cache_dir)
    else:
         draft_base = default_draft_base
         
    draft_path = _get_snapshot_path(draft_base)

    return model_name, model_path, draft_path


def load_dataset_token_ids(
    dataset_name: str,
    model_path: str,
    num_prompts: int,
    input_len: int,
    use_chat_template: bool = False,
    prompt_offset: int = 0,
    strict: bool = False,
) -> Optional[List[List[int]]]:
    """Load and tokenize dataset prompts to token ids, padding/truncating to target length.

    target_len = max(len(text_tokens), input_len)
    """
    if prompt_offset < 0:
        raise ValueError("prompt_offset must be nonnegative")
    if dataset_name not in DATASET_PATHS:
        if strict:
            raise ValueError(f"Unknown dataset {dataset_name}")
        print(
            f"Warning: Unknown dataset {dataset_name}, falling back to random tokens")
        return None

    dataset_file_path = DATASET_PATHS[dataset_name]
    if not os.path.exists(dataset_file_path):
        if strict:
            raise FileNotFoundError(f"Dataset file not found at {dataset_file_path}")
        print(
            f"Warning: Dataset file not found at {dataset_file_path}, falling back to random tokens")
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        prompts: List[List[int]] = []
        with open(dataset_file_path, "r") as f:
            for row_idx, line in enumerate(f):
                if row_idx < prompt_offset:
                    continue
                if len(prompts) >= num_prompts:
                    break
                data = json.loads(line.strip())
                text: str = data["text"]
                if use_chat_template and hasattr(tokenizer, 'apply_chat_template'):
                    tokens = tokenizer.apply_chat_template(
                        [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": text}],
                        add_generation_prompt=True,
                    )
                else:
                    tokens = tokenizer.encode(text, add_special_tokens=False)

                target_len = max(len(tokens), input_len)

                if len(tokens) >= target_len:
                    truncated_tokens = tokens[:target_len]
                else:
                    truncated_tokens = tokens
                prompts.append(truncated_tokens)
        if strict and len(prompts) != num_prompts:
            raise ValueError(
                f"Dataset {dataset_name} has only {len(prompts)} prompts after offset "
                f"{prompt_offset}; expected {num_prompts}")
        return prompts
    except Exception as e:
        if strict:
            raise ValueError(f"Error loading {dataset_name} prompts: {e}") from e
        print(
            f"Warning: Error loading {dataset_name} prompts: {e}, falling back to random tokens")
        return None


def load_all_dataset_token_ids(
    model_path: str,
    num_prompts_per_dataset: int,
    input_len: int,
    use_chat_template: bool = False,
    prompt_offset: int = 0,
    strict: bool = False,
    return_metadata: bool = False,
) -> List[List[int]] | Tuple[List[List[int]], List[dict]]:
    """Load tokenized prompts from a union of datasets, falling back to random when needed."""
    datasets = ["humaneval", "alpaca", "gsm", "ultrafeedback"]
    all_prompts: List[List[int]] = []
    metadata: List[dict] = []

    for dataset_name in datasets:
        print(
            f"Loading {num_prompts_per_dataset} prompts from {dataset_name}...")
        dataset_prompts = load_dataset_token_ids(
            dataset_name, model_path, num_prompts_per_dataset, input_len,
            use_chat_template=use_chat_template, prompt_offset=prompt_offset,
            strict=strict)
        if dataset_prompts is not None:
            actual_count = len(dataset_prompts)
            metadata.extend({
                "dataset": dataset_name,
                "dataset_row": prompt_offset + index,
                "split": "unspecified",
            } for index in range(actual_count))
            if len(dataset_prompts) < num_prompts_per_dataset:
                missing = num_prompts_per_dataset - len(dataset_prompts)
                print(
                    f"Warning: {dataset_name} returned {len(dataset_prompts)} prompts; "
                    f"adding {missing} random prompts")
                dataset_prompts.extend([
                    [randint(0, 10000) for _ in range(input_len)]
                    for _ in range(missing)
                ])
                metadata.extend({
                    "dataset": "random", "dataset_row": None,
                    "split": "fallback",
                } for _ in range(missing))
            all_prompts.extend(dataset_prompts)
        else:
            if strict:
                raise ValueError(f"Failed to load required dataset {dataset_name}")
            print(
                f"Failed to load {dataset_name}, adding random tokens instead")
            random_prompts = [[randint(0, 10000) for _ in range(
                input_len)] for _ in range(num_prompts_per_dataset)]
            all_prompts.extend(random_prompts)
            metadata.extend({
                "dataset": "random", "dataset_row": None,
                "split": "fallback",
            } for _ in range(num_prompts_per_dataset))

    print(f"Total prompts loaded: {len(all_prompts)}")
    return (all_prompts, metadata) if return_metadata else all_prompts


def selected_dataset_name(args) -> str:
    if getattr(args, "all", False):
        return "all"
    for flag, name in (
        (getattr(args, "humaneval", False), "humaneval"),
        (getattr(args, "alpaca", False), "alpaca"),
        (getattr(args, "c4", False), "c4"),
        (getattr(args, "ultrafeedback", False), "ultrafeedback"),
        (getattr(args, "random", False), "random"),
        (getattr(args, "example", False), "example"),
    ):
        if flag:
            return name
    return "gsm"


def generate_benchmark_inputs(
    args,
    model_path: str,
    return_metadata: bool = False,
):
    """Create input prompts.

    Returns (string_prompts, prompt_token_ids, original_prompts), with source
    metadata appended when ``return_metadata=True``.
    - string_prompts: list[str] when --example is used (chat template applied)
    - prompt_token_ids: list[list[int]] in dataset/random/all modes
    - original_prompts: for display when --example
    """
    def result(string_prompts, token_ids, original_prompts, metadata):
        values = (string_prompts, token_ids, original_prompts)
        return (*values, metadata) if return_metadata else values

    modes = [name for name in (
        "example", "humaneval", "alpaca", "c4", "ultrafeedback", "random", "all"
    ) if getattr(args, name, False)]
    if len(modes) > 1:
        raise ValueError(f"Input source modes are mutually exclusive: {', '.join(modes)}")
    prompt_offset = getattr(args, "prompt_offset", 0)
    if prompt_offset < 0:
        raise ValueError("prompt_offset must be nonnegative")

    if getattr(args, "example", False):
        example_prompts = [
            "introduce yourself",
            "explain the concept of recursion",
            "describe the color blue",
            "what are you doing?",
            "how do you feel?",
            "what's the weather like today?",
            "tell me a joke",
            "what is the meaning of life?",
        ]
        selected_prompts = example_prompts[prompt_offset:prompt_offset + args.numseqs]
        if not selected_prompts:
            raise ValueError("example prompt offset is outside the available examples")

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        string_prompts = selected_prompts
        metadata = [{
            "dataset": "example", "dataset_row": prompt_offset + index,
            "split": "unspecified",
        } for index in range(len(selected_prompts))]
        return result(string_prompts, None, selected_prompts, metadata)

    if getattr(args, "random", False):
        prompt_token_ids = [[randint(0, 10000) for _ in range(
            args.input_len)] for _ in range(args.numseqs)]
        metadata = [{
            "dataset": "random", "dataset_row": None, "split": "generated",
        } for _ in prompt_token_ids]
        return result(None, prompt_token_ids, None, metadata)

    use_chat_template = getattr(args, "chat_template", False) or getattr(args, "eagle", False)
    strict = getattr(args, "strict_dataset", False)

    if getattr(args, "all", False):
        token_ids, metadata = load_all_dataset_token_ids(
            model_path, args.numseqs, args.input_len,
            use_chat_template=use_chat_template, prompt_offset=prompt_offset,
            strict=strict, return_metadata=True)
        if not token_ids:
            if strict:
                raise ValueError("All-dataset mode produced no prompts")
            print("Warning: All dataset loading failed, falling back to random tokens")
            token_ids = [[randint(0, 10000) for _ in range(
                args.input_len)] for _ in range(args.numseqs * 4)]
            metadata = [{
                "dataset": "random", "dataset_row": None, "split": "fallback",
            } for _ in token_ids]
        return result(None, token_ids, None, metadata)

    # Single dataset case
    if getattr(args, "humaneval", False):
        dataset_name = "humaneval"
    elif getattr(args, "alpaca", False):
        dataset_name = "alpaca"
    elif getattr(args, "c4", False):
        dataset_name = "c4"
    elif getattr(args, "ultrafeedback", False):
        dataset_name = "ultrafeedback"
    else:
        dataset_name = "gsm"

    dataset_prompts = load_dataset_token_ids(
        dataset_name, model_path, args.numseqs, args.input_len,
        use_chat_template=use_chat_template, prompt_offset=prompt_offset,
        strict=strict)
    if dataset_prompts is None:
        if strict:
            raise ValueError(f"Dataset {dataset_name} produced no prompts")
        token_ids = [[randint(0, 10000) for _ in range(args.input_len)]
                     for _ in range(args.numseqs)]
        metadata = [{
            "dataset": "random", "dataset_row": None, "split": "fallback",
        } for _ in token_ids]
    else:
        token_ids = dataset_prompts
        metadata = [{
            "dataset": dataset_name,
            "dataset_row": prompt_offset + index,
            "split": "unspecified",
        } for index in range(len(token_ids))]
    return result(None, token_ids, None, metadata)
