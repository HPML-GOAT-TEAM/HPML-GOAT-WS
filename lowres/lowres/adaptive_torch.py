"""Adaptive fan-out as it would run inside the SSD engine (torch, GPU-side, no host sync).

The engine forks recovery tokens in `ssd/utils/async_helpers/async_spec_helpers.py::
get_forked_recovery_tokens_from_logits`: one topk over the vocabulary, then a per-row count tensor
`counts_b [B, K+1]` masks it down to MQ_LEN = sum(F) slots per row. With a fixed budget, an adaptive
allocation only replaces `counts_b`, so every buffer and the tree shape stay the same. The other
change is the per-slot position index (`_fan_idx_hit` in draft_runner.py), which becomes per row.

`fork_fixed` copies the engine's path (hit case); `fork_adaptive` is the drop-in replacement.
Both return (tokens [B, MQ_LEN], position index [B * MQ_LEN]).
"""
import torch


def adaptive_counts(P: torch.Tensor, budget: int, fmin: int = 1) -> torch.Tensor:
    """Torch twin of `fanout.adaptive_alloc`. P: [B, K+1, fmax+1] sorted draft probabilities."""
    Bsz, K1, _ = P.shape
    K, fmax = K1 - 1, P.shape[2] - 1
    c = P[:, :, 0]
    ones = torch.ones(Bsz, 1, dtype=P.dtype, device=P.device)
    reach = torch.cumprod(torch.cat([ones, c[:, :K]], 1), 1)
    w = reach * torch.cat([1 - c[:, :K], ones], 1)
    marg = torch.empty(Bsz, K1, fmax, dtype=P.dtype, device=P.device)
    marg[:, :K] = P[:, :K, 1:] / (1 - c[:, :K, None]).clamp_min(1e-6)
    marg[:, K] = P[:, K, :fmax]
    marg = marg * w[:, :, None]
    marg[:, :, :fmin] = float("inf")
    top = marg.view(Bsz, -1).topk(budget, dim=1).indices                 # [B, budget]
    return torch.zeros(Bsz, K1, dtype=torch.int64, device=P.device).scatter_add_(
        1, top // fmax, torch.ones_like(top))


def _masked_fork(logits, returned_tokens, counts, k_max):
    B, K1, _ = logits.shape
    logits = logits.clone()
    logits[:, :-1, :] = logits[:, :-1, :].scatter(2, returned_tokens[:, 1:].unsqueeze(2), float("-inf"))
    top = torch.topk(logits, k_max, dim=-1)
    mask = torch.arange(k_max, device=logits.device).view(1, 1, -1) < counts.view(B, K1, 1)
    toks = top.indices.masked_select(mask).view(B, -1)
    pos = torch.repeat_interleave(torch.arange(K1, device=logits.device).repeat(B), counts.reshape(-1),
                                  output_size=toks.numel())  # size known: no second host sync
    return toks, pos, top.values


def fork_fixed(logits, returned_tokens, fan_out_list):
    """Engine path with a static list (hit and miss lists equal, as at batch size 1 with JIT backup)."""
    B = logits.shape[0]
    counts = torch.as_tensor(fan_out_list, device=logits.device).view(1, -1).expand(B, -1)
    toks, pos, _ = _masked_fork(logits, returned_tokens, counts, max(fan_out_list))
    return toks, pos


def fork_adaptive(logits, returned_tokens, budget, fmin=1, fmax=30):
    """Adaptive path. Greedy only: assumes returned_tokens[:, 1:] is the draft's argmax at k < K,
    so the top-(fmax+1) of the unmasked distribution is what the allocation needs.
    shortcut: greedy only, as in the paper's evaluation; sampling needs the returned token's own prob.
    """
    probs = torch.softmax(logits.float(), dim=-1)
    P = torch.topk(probs, fmax + 1, dim=-1).values                       # [B, K+1, fmax+1]
    counts = adaptive_counts(P, budget, fmin)
    toks, pos, _ = _masked_fork(logits, returned_tokens, counts, fmax)
    return toks, pos


def _greedy_candidates(logits, n):
    """Greedy: the returned token at k < K is the draft's argmax, so forked candidates are ranks 1..n
    there and ranks 0..n-1 at k = K. One topk, no clone/scatter of the full vocabulary."""
    top = torch.topk(logits, n + 1, dim=-1)
    cand = torch.cat([top.indices[:, :-1, 1:], top.indices[:, -1:, :n]], 1)   # [B, K+1, n]
    return top, cand


def _select(cand, counts, budget):
    """Static-shape selection (CUDA-graph capturable): rows sum to the same budget, so the kept slots
    are the `budget` smallest keys, already in (position, rank) order. No masked_select host sync."""
    B, K1, n = cand.shape
    slot = torch.arange(K1 * n, device=cand.device).view(1, K1, n)
    keep = torch.arange(n, device=cand.device).view(1, 1, -1) < counts.view(B, K1, 1)
    key = torch.where(keep, slot, slot + K1 * n).view(B, -1)
    idx = key.topk(budget, dim=1, largest=False, sorted=True).indices        # [B, budget]
    return cand.view(B, -1).gather(1, idx), (idx // n).view(-1)


def fork_fixed_fast(logits, fan_out_list, counts=None):
    """Static list, greedy fast path: the fair baseline for `fork_adaptive_fast`.
    counts: the list as a [K+1] device tensor, made once outside CUDA-graph capture."""
    counts = torch.as_tensor(fan_out_list, device=logits.device) if counts is None else counts
    _, cand = _greedy_candidates(logits, max(fan_out_list))
    return _select(cand, counts.view(1, -1).expand(logits.shape[0], -1), sum(fan_out_list))


def fork_adaptive_fast(logits, budget, fmin=1, fmax=30):
    """Adaptive, greedy fast path: probabilities of the top fmax+1 from one logsumexp."""
    top, cand = _greedy_candidates(logits, fmax)
    P = torch.exp(top.values.float() - torch.logsumexp(logits.float(), -1, keepdim=True))
    return _select(cand, adaptive_counts(P, budget, fmin), budget)
