import os
import uuid
from dataclasses import dataclass
from transformers import AutoConfig
import torch
from ssd.paths import DEFAULT_TARGET, DEFAULT_DRAFT

@dataclass
class Config:
    model: str = DEFAULT_TARGET
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 1 
    max_model_len: int = 4096 
    gpu_memory_utilization: float = 0.7
    num_gpus: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    device: torch.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # spec config args
    draft_hf_config: AutoConfig | None = None
    speculate: bool = False 
    draft: str = DEFAULT_DRAFT
    speculate_k: int = 1
    draft_async: bool = False
    
    # async spec only
    async_fan_out: int = 3
    fan_out_list: list[int] | None = None
    fan_out_list_miss: list[int] | None = None
    sampler_x: float | None = None 
    jit_speculate: bool = False 

    # Optional research tracing. Disabled in throughput runs.
    trace_dir: str | None = None
    trace_rank_depth: int = 24
    trace_run_id: str | None = None

    # eagle3
    use_eagle: bool = False 
    eagle_layers: list[int] | None = None   
    d_model_target: int | None = None
    tokenizer_path: str | None = None

    # Debugging
    verbose: bool = False 
    debug_mode: bool = False 
    max_steps: int | None = None

    @property
    def max_blocks(self): 
        return (self.max_model_len + self.kvcache_block_size - 1) // self.kvcache_block_size

    def __post_init__(self):
        model = self.model 
        assert os.path.isdir(model)

        assert 1 <= self.num_gpus <= 8 # this codebase only works on one node 
        self.hf_config = AutoConfig.from_pretrained(model)
        self.max_model_len = min(
            self.max_model_len, self.hf_config.max_position_embeddings) 
        if self.speculate: 
            draft = self.draft
            self.draft_hf_config = AutoConfig.from_pretrained(draft)
            self.max_model_len = min(
                self.max_model_len, self.draft_hf_config.max_position_embeddings)
            if self.draft_async:
                if (not isinstance(self.speculate_k, int) or
                        isinstance(self.speculate_k, bool) or self.speculate_k < 1):
                    raise ValueError("speculate_k must be a positive integer")
                if (not isinstance(self.async_fan_out, int) or
                        isinstance(self.async_fan_out, bool) or self.async_fan_out <= 0):
                    raise ValueError("async_fan_out must be a positive integer")
                if self.fan_out_list is None:
                    self.fan_out_list = [self.async_fan_out] * (self.speculate_k + 1)
                if self.fan_out_list_miss is None:
                    self.fan_out_list_miss = list(self.fan_out_list)

                vocab_size = self.draft_hf_config.vocab_size
                self.fan_out_list = self._validate_fan_out_list(
                    "fan_out_list", self.fan_out_list, vocab_size)
                self.fan_out_list_miss = self._validate_fan_out_list(
                    "fan_out_list_miss", self.fan_out_list_miss, vocab_size)
                self.MQ_LEN = sum(self.fan_out_list)
                expected_budget = self.async_fan_out * (self.speculate_k + 1)
                if self.MQ_LEN != expected_budget:
                    raise ValueError(
                        "fan-out lists must preserve the fixed async_fan_out budget "
                        f"({expected_budget})")
                if sum(self.fan_out_list_miss) != self.MQ_LEN:
                    raise ValueError(
                        "fan_out_list_miss must have the same total budget as fan_out_list")

        if self.trace_dir is not None:
            if not isinstance(self.trace_dir, str) or not self.trace_dir.strip():
                raise ValueError("trace_dir must be a nonempty path string")
            if not self.speculate or not self.draft_async:
                raise ValueError("research tracing requires async speculative decoding")
            if (not isinstance(self.trace_rank_depth, int) or
                    isinstance(self.trace_rank_depth, bool) or self.trace_rank_depth <= 0):
                raise ValueError("trace_rank_depth must be a positive integer")
            minimum_depth = max(max(self.fan_out_list), max(self.fan_out_list_miss))
            if self.trace_rank_depth < minimum_depth:
                raise ValueError(
                    f"trace_rank_depth must be at least the maximum fan-out ({minimum_depth})")
            ranking_capacity = (
                self.draft_hf_config.vocab_size - 1
                if self.speculate_k > 0 else self.draft_hf_config.vocab_size)
            if self.trace_rank_depth > ranking_capacity:
                raise ValueError(
                    "trace_rank_depth exceeds the per-position candidate capacity "
                    f"({ranking_capacity})")
            if (self.trace_run_id is not None and
                    (not isinstance(self.trace_run_id, str) or not self.trace_run_id.strip())):
                raise ValueError("trace_run_id must be a nonempty string")
            if self.trace_run_id is None:
                self.trace_run_id = uuid.uuid4().hex

        if self.use_eagle:
            if self.eagle_layers is None:
                L = self.hf_config.num_hidden_layers
                # self.eagle_layers = [3, L//2, L-3]
                self.eagle_layers = [2, L//2, L-3] # [2, 16, 29] outputs, ie. [3, L//2+1, L-2] inputs
                print(f'[Config] just set eagle_layers={self.eagle_layers}', flush=True)
            # Eagle draft must use target's rope_theta (draft config may default to wrong value)
            if self.speculate and self.draft_hf_config is not None:
                target_rope_theta = getattr(self.hf_config, 'rope_theta', 500000.0)
                draft_rope_theta = getattr(self.draft_hf_config, 'rope_theta', 10000.0)
                if target_rope_theta != draft_rope_theta:
                    print(f'[Config] Overriding eagle draft rope_theta: {draft_rope_theta} -> {target_rope_theta}', flush=True)
                    self.draft_hf_config.rope_theta = target_rope_theta
                # Also override max_position_embeddings for correct RoPE cache size
                # NOTE: Do NOT change max_model_len here - it was already correctly capped.
                # Only change draft_hf_config.max_position_embeddings for RoPE.
                target_max_pos = getattr(self.hf_config, 'max_position_embeddings', 8192)
                draft_max_pos = getattr(self.draft_hf_config, 'max_position_embeddings', 2048)
                if target_max_pos != draft_max_pos:
                    print(f'[Config] Overriding eagle draft max_position_embeddings: {draft_max_pos} -> {target_max_pos}', flush=True)
                    self.draft_hf_config.max_position_embeddings = target_max_pos
        
        assert self.max_num_batched_tokens >= self.max_model_len

    def _validate_fan_out_list(self, name: str, values: list[int], vocab_size: int) -> list[int]:
        if not isinstance(values, list) or len(values) != self.speculate_k + 1:
            raise ValueError(f"{name} must contain speculate_k + 1 entries")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
            raise ValueError(f"{name} entries must be integers")
        if any(value < 0 for value in values):
            raise ValueError(f"{name} entries must be nonnegative")
        capacities = [vocab_size - 1] * self.speculate_k + [vocab_size]
        if any(value > capacity for value, capacity in zip(values, capacities)):
            raise ValueError(f"{name} exceeds the available candidate capacity")
        return list(values)
