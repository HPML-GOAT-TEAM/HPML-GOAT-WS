"""Offline fixed-F replay for the versioned SSD engine event schema.

The target and draft streams may be separate JSONL files. A cache lookup joins
to its prediction by the explicit
``(source_cache_epoch, seq_id, source_verification_round)`` key and to target
verification by ``(seq_id, source_verification_round)``. Target events do not
have, and replay never invents, a cache epoch.

Legacy merged rows remain readable only when marked ``"alignment":"unaligned"``.
They cannot validate observed cache behavior or support target-informed bounds.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import argparse
import csv
import json
from pathlib import Path
import string
from typing import Any, Iterable, Sequence

import numpy as np

try:
    from .prefix_dp import exact_budget_prefix_dp
except ImportError:  # Direct script execution from this directory.
    from prefix_dp import exact_budget_prefix_dp


INITIAL_EMPTY = "initial_empty"
CACHE_REPLACEMENT = "cache_replacement"
PREEMPTION = "preemption"
COMPLETION = "completion"
MISSING_OR_CORRUPT = "missing_or_corrupt"
REPLAY_DISAGREEMENT_DETAIL = "logged allocation does not reproduce observed_hit"
SUPPORTED_SCHEMA_VERSION = 1
DEFAULT_GEOMETRIC = (4, 4, 3, 3, 2, 2, 2, 4)
DEFAULT_STATIC_DP = (6, 5, 3, 3, 2, 2, 1, 2)
COUNTERFACTUAL_TIE_LIMITATION = (
    "Counterfactual coverage is exact for the recorded extended ranking. "
    "Under tied logits, runtime torch.topk at a different fan-out may select a "
    "different candidate subset, so changed allocations require GPU validation."
)
EXCLUSION_REASONS = frozenset({
    INITIAL_EMPTY, CACHE_REPLACEMENT, PREEMPTION, COMPLETION,
    MISSING_OR_CORRUPT,
})


@dataclass(frozen=True)
class RequestMetadata:
    request_id: str
    seq_id: str | int
    prompt_hash: str
    dataset: str | None = None
    dataset_row: int | str | None = None
    split: str | None = None
    prompt_index: int | None = None


@dataclass(frozen=True)
class TraceRound:
    request_id: str
    k: int
    recovery_token: int
    candidates: tuple[int, ...]
    alignment: str = "unaligned"
    seq_id: str | int | None = None
    spec_round: int | None = None
    cache_epoch: int | None = None  # Legacy only; target events have no epoch.
    source_verification_round: int | None = None
    source_cache_epoch: int | None = None
    logged_allocation: tuple[int, ...] = ()
    observed_eligible_hit: bool | None = None
    lookup_spec_round: int | None = None
    lookup_key: tuple[int, int, int] | None = None
    prompt_hash: str | None = None
    dataset: str | None = None
    dataset_row: int | str | None = None
    split: str | None = None


@dataclass(frozen=True)
class TraceExclusion:
    request_id: str | None
    seq_id: str | int | None
    spec_round: int | None
    cache_epoch: int | None
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class ReplayTrace:
    records: tuple[TraceRound, ...]
    exclusions: tuple[TraceExclusion, ...]
    alignment: str
    target_informed_bounds: str = "unavailable_real_trace"
    request_metadata: tuple[RequestMetadata, ...] = ()
    schema_version: int | None = None
    run_id: str | None = None
    result_provenance: str = "cpu-replayed"

    @property
    def exclusion_counts(self) -> dict[str, int]:
        counts = Counter(exclusion.reason for exclusion in self.exclusions)
        return {reason: counts.get(reason, 0) for reason in sorted(EXCLUSION_REASONS)}

    @property
    def replay_disagreement_count(self) -> int:
        return sum(
            exclusion.detail == REPLAY_DISAGREEMENT_DETAIL
            for exclusion in self.exclusions)


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _valid_seq_id(value: Any) -> bool:
    return ((_is_int(value) and value >= 0) or
            (isinstance(value, str) and bool(value)))


def _event_type(event: dict[str, Any]) -> str | None:
    value = event.get("event_type", event.get("event"))
    return value if isinstance(value, str) else None


def _seq_round_key(event: dict[str, Any], round_field: str = "spec_round"):
    seq_id, spec_round = event.get("seq_id"), event.get(round_field)
    if not _valid_seq_id(seq_id) or not _is_int(spec_round) or spec_round < 0:
        return None
    return seq_id, int(spec_round)


def _prediction_key(event: dict[str, Any]):
    seq_round = _seq_round_key(event)
    epoch = event.get("cache_epoch")
    if seq_round is None or not _is_int(epoch) or epoch < 0:
        return None
    return int(epoch), seq_round[0], seq_round[1]


def _request_id(*events: dict[str, Any]) -> str | None:
    for event in events:
        value = event.get("request_id")
        if isinstance(value, str) and value:
            return value
    return None


def _exclusion(event: dict[str, Any], reason: str, detail: str = "",
               source_epoch: int | None = None) -> TraceExclusion:
    key = _seq_round_key(event)
    return TraceExclusion(
        _request_id(event), key[0] if key else event.get("seq_id"),
        key[1] if key else event.get("spec_round"), source_epoch,
        reason, detail,
    )


def _normalize_reason(value: Any) -> str | None:
    aliases = {
        "initial": INITIAL_EMPTY, "empty": INITIAL_EMPTY, "initial_empty": INITIAL_EMPTY,
        "replacement": CACHE_REPLACEMENT, "replaced": CACHE_REPLACEMENT,
        "eviction": CACHE_REPLACEMENT, "evicted": CACHE_REPLACEMENT,
        "cache_replacement": CACHE_REPLACEMENT,
        "preempt": PREEMPTION, "preempted": PREEMPTION, "preemption": PREEMPTION,
        "complete": COMPLETION, "completed": COMPLETION, "completion": COMPLETION,
        "missing": MISSING_OR_CORRUPT, "corrupt": MISSING_OR_CORRUPT,
        "missing_or_corrupt": MISSING_OR_CORRUPT,
    }
    return aliases.get(value.lower()) if isinstance(value, str) else None


def _parse_rankings(
    events: Sequence[dict[str, Any]], K: int, R: int,
    lookup_allocation: Any = None,
):
    """Return rankings and allocation, or a detail describing corrupt input."""
    rows: dict[int, tuple[int, ...]] = {}
    allocations = [lookup_allocation] if lookup_allocation is not None else []
    for event in events:
        raw_allocation = event.get("allocation", event.get("logged_allocation"))
        if raw_allocation is not None:
            allocations.append(raw_allocation)

        raw = event.get("candidate_rankings", event.get("candidates_by_k"))
        if raw is None and _is_int(event.get("k")):
            raw = {int(event["k"]): event.get("candidates")}
        if isinstance(raw, list):
            raw = {k: row for k, row in enumerate(raw)}
        if not isinstance(raw, dict):
            return None, None, "missing candidate rankings"
        for raw_k, row in raw.items():
            try:
                k = int(raw_k)
            except (TypeError, ValueError):
                return None, None, "invalid candidate-rank key"
            if (not 0 <= k <= K or not isinstance(row, list) or len(row) < R or
                    any(not _is_int(token) or token < 0 for token in row[:R]) or
                    len(set(row[:R])) != R):
                return None, None, f"invalid candidates for k={raw_k}"
            parsed = tuple(int(token) for token in row[:R])
            if k in rows and rows[k] != parsed:
                return None, None, f"conflicting candidates for k={k}"
            rows[k] = parsed

    parsed_allocations = []
    for allocation in allocations:
        if (not isinstance(allocation, (list, tuple)) or len(allocation) != K + 1 or
                any(not _is_int(value) or value < 0 or value > R for value in allocation)):
            return None, None, "invalid logged allocation"
        parsed_allocations.append(tuple(int(value) for value in allocation))
    if set(rows) != set(range(K + 1)):
        return None, None, "candidate rankings do not cover every k"
    if not parsed_allocations or any(
            allocation != parsed_allocations[0] for allocation in parsed_allocations[1:]):
        return None, None, "missing or conflicting logged allocation"
    return tuple(rows[k] for k in range(K + 1)), parsed_allocations[0], None


def _parse_outcome(target: dict[str, Any], lookup: dict[str, Any], K: int):
    k = target.get("k", target.get("accepted_prefix"))
    accepted_prefix = target.get("accepted_prefix", k)
    token = target.get("recovery_token")
    if (not _is_int(k) or not _is_int(accepted_prefix) or k != accepted_prefix or
            not 0 <= k <= K or not _is_int(token) or token < 0):
        return None, "invalid target outcome"

    raw_lookup_key = lookup.get("lookup_key")
    abstract = "eligible" in lookup or "cache_hit" in lookup
    if raw_lookup_key is None and abstract:
        lookup_key = (int(lookup["seq_id"]), int(k), int(token)) if _is_int(lookup["seq_id"]) else None
    elif (not isinstance(raw_lookup_key, list) or len(raw_lookup_key) != 3 or
          any(not _is_int(value) for value in raw_lookup_key)):
        return None, "invalid or missing lookup_key"
    else:
        lookup_key = tuple(int(value) for value in raw_lookup_key)
        if lookup_key != (target["seq_id"], int(k), int(token)):
            return None, "lookup_key does not match target outcome"

    target_lookup_key = target.get("lookup_key")
    if target_lookup_key is not None and target_lookup_key != list(lookup_key):
        return None, "target and cache lookup keys disagree"
    lookup_prefix = lookup.get("accepted_prefix")
    if lookup_prefix is not None and lookup_prefix != k:
        return None, "lookup accepted_prefix disagrees with target"
    lookup_token = lookup.get("recovery_token")
    if lookup_token is not None and lookup_token != token:
        return None, "lookup recovery token disagrees with target"
    return (int(k), int(token), lookup_key), None


def _valid_prompt_hash(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64 and
            all(character in string.hexdigits for character in value))


def _parse_request_metadata(events, exclusions):
    by_seq: dict[str | int, RequestMetadata] = {}
    for event in events:
        seq_id, request_id, prompt_hash = (event.get("seq_id"), event.get("request_id"),
                                           event.get("prompt_hash"))
        prompt_index = event.get("prompt_index")
        if (not _valid_seq_id(seq_id) or not isinstance(request_id, str) or not request_id or
                not _valid_prompt_hash(prompt_hash) or
                (prompt_index is not None and (not _is_int(prompt_index) or prompt_index < 0))):
            exclusions.append(_exclusion(event, MISSING_OR_CORRUPT,
                                         "invalid request_created metadata"))
            continue
        metadata = RequestMetadata(
            request_id, seq_id, prompt_hash, event.get("dataset"), event.get("dataset_row"),
            event.get("split"), int(prompt_index) if prompt_index is not None else None,
        )
        if seq_id in by_seq and by_seq[seq_id] != metadata:
            exclusions.append(_exclusion(event, MISSING_OR_CORRUPT,
                                         "conflicting request_created metadata"))
            continue
        by_seq[seq_id] = metadata
    return by_seq


def _event_identity(events: Sequence[dict[str, Any]]) -> tuple[int, str]:
    identities = set()
    for event in events:
        version, run_id = event.get("schema_version"), event.get("run_id")
        if not _is_int(version) or version != SUPPORTED_SCHEMA_VERSION:
            raise ValueError(
                f"all engine events require schema_version={SUPPORTED_SCHEMA_VERSION}")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("all engine events require a nonempty run_id")
        identities.add((version, run_id))
    if len(identities) != 1:
        raise ValueError("target and draft events must have one identical schema_version/run_id")
    return next(iter(identities))


def align_events(
    events: Iterable[dict[str, Any]], K: int, R: int, *, abstract: bool = False,
) -> ReplayTrace:
    """Align events explicitly; unversioned fixtures require ``abstract=True``."""
    if not 1 <= K <= 10000 or not 1 <= R:
        raise ValueError("invalid K/R")
    events = list(events)
    if abstract:
        if any("schema_version" in event or "run_id" in event
               for event in events if isinstance(event, dict)):
            raise ValueError("abstract events must be explicitly unversioned")
        schema_version, run_id = None, None
    else:
        if not events or any(not isinstance(event, dict) for event in events):
            raise ValueError("versioned engine trace must contain event objects")
        schema_version, run_id = _event_identity(events)
    predictions: dict[tuple[int, str | int, int], list[dict[str, Any]]] = defaultdict(list)
    lookups: dict[tuple[str | int, int], list[dict[str, Any]]] = defaultdict(list)
    targets: dict[tuple[str | int, int], list[dict[str, Any]]] = defaultdict(list)
    lifecycle_events: list[dict[str, Any]] = []
    request_events: list[dict[str, Any]] = []
    exclusions: list[TraceExclusion] = []

    for event in events:
        if not isinstance(event, dict):
            exclusions.append(TraceExclusion(None, None, None, None, MISSING_OR_CORRUPT,
                                             "event is not an object"))
            continue
        kind = _event_type(event)
        if kind == "request_created":
            request_events.append(event)
        elif kind == "prediction_created":
            key = _prediction_key(event)
            if key is None:
                exclusions.append(_exclusion(event, MISSING_OR_CORRUPT,
                                             "invalid prediction alignment key"))
            else:
                if key in predictions:
                    raise ValueError(f"duplicate prediction key: {key}")
                predictions[key].append(event)
        elif kind == "lifecycle":
            lifecycle_events.append(event)
        elif kind in {"cache_lookup", "target_verification"}:
            key = _seq_round_key(event)
            if key is None:
                exclusions.append(_exclusion(event, MISSING_OR_CORRUPT,
                                             f"invalid {kind} alignment key"))
            elif kind == "cache_lookup":
                lookups[key].append(event)
            elif kind == "target_verification":
                targets[key].append(event)
        elif kind == "trace_overhead":
            continue
        else:
            exclusions.append(_exclusion(event, MISSING_OR_CORRUPT, "unknown event type"))

    request_by_seq = _parse_request_metadata(request_events, exclusions)
    lifecycle_by_source: dict[tuple[str | int, int], list[dict[str, Any]]] = defaultdict(list)
    for event in lifecycle_events:
        pending_round = event.get("pending_lookup_round")
        if pending_round is not None:
            if (not _is_int(pending_round) or pending_round < 0 or
                    not _valid_seq_id(event.get("seq_id"))):
                exclusions.append(_exclusion(event, MISSING_OR_CORRUPT,
                                             "invalid lifecycle alignment key"))
                continue
            lifecycle_by_source[(event["seq_id"], int(pending_round))].append(event)

    records: list[TraceRound] = []
    referenced_targets: set[tuple[str | int, int]] = set()
    handled_lifecycle: set[int] = set()
    for _, lookup_events in lookups.items():
        lookup = lookup_events[0]
        if len(lookup_events) != 1:
            exclusions.append(_exclusion(lookup, MISSING_OR_CORRUPT, "duplicate cache lookup"))
            continue

        state = lookup.get("cache_state")
        source_round = lookup.get("source_verification_round")
        source_epoch = lookup.get("source_cache_epoch")
        observed_hit = lookup.get("observed_hit", lookup.get("cache_hit"))
        abstract_eligible = lookup.get("eligible")
        if state is None and isinstance(abstract_eligible, bool):
            state = "active" if abstract_eligible else lookup.get("exclusion_reason", "missing")

        if state == INITIAL_EMPTY:
            if source_round is not None or source_epoch is not None or observed_hit is not False:
                exclusions.append(_exclusion(lookup, MISSING_OR_CORRUPT,
                                             "invalid initial_empty lookup"))
            else:
                exclusions.append(_exclusion(lookup, INITIAL_EMPTY, "initial cache has no source"))
            continue
        explicit_reason = _normalize_reason(state)
        if state != "active" and explicit_reason is not None:
            exclusions.append(_exclusion(lookup, explicit_reason, "ineligible cache state"))
            continue
        if (state != "active" or not isinstance(observed_hit, bool) or
                not _is_int(source_round) or source_round < 0 or
                not _is_int(source_epoch) or source_epoch < 0):
            exclusions.append(_exclusion(lookup, MISSING_OR_CORRUPT,
                                         "active lookup lacks observed_hit or explicit source fields"))
            continue

        source_target_key = (lookup["seq_id"], int(source_round))
        source_prediction_key = (int(source_epoch), lookup["seq_id"], int(source_round))
        linked_lifecycle = lifecycle_by_source.get(source_target_key, [])
        if linked_lifecycle:
            lifecycle = linked_lifecycle[0]
            reason = _normalize_reason(lifecycle.get("action"))
            exclusions.append(_exclusion(lookup, reason or MISSING_OR_CORRUPT,
                                         "lookup source was invalidated by lifecycle",
                                         int(source_epoch)))
            handled_lifecycle.add(id(lifecycle))
            continue

        target_events = targets.get(source_target_key, [])
        prediction_events = predictions.get(source_prediction_key, [])
        referenced_targets.add(source_target_key)
        if len(target_events) != 1:
            exclusions.append(_exclusion(
                lookup, MISSING_OR_CORRUPT,
                "source target verification is unavailable or duplicated", int(source_epoch)))
            continue
        if not prediction_events:
            replacement = (not prediction_events and any(
                key[1:] == source_prediction_key[1:] for key in predictions
            ))
            exclusions.append(_exclusion(
                lookup, CACHE_REPLACEMENT if replacement else MISSING_OR_CORRUPT,
                "source prediction is unavailable", int(source_epoch)))
            continue
        target = target_events[0]
        request_id = _request_id(lookup, target, prediction_events[0])
        request_ids = [
            event.get("request_id") for event in (lookup, target, *prediction_events)
            if event.get("request_id") is not None
        ]
        if (request_id is None or not all(isinstance(value, str) and value for value in request_ids) or
                len(set(request_ids)) != 1):
            exclusions.append(_exclusion(lookup, MISSING_OR_CORRUPT,
                                         "missing or conflicting request IDs", int(source_epoch)))
            continue
        metadata = request_by_seq.get(lookup["seq_id"])
        if metadata is None:
            exclusions.append(_exclusion(lookup, MISSING_OR_CORRUPT,
                                         "eligible lookup lacks valid request_created metadata",
                                         int(source_epoch)))
            continue
        if metadata.request_id != request_id:
            exclusions.append(_exclusion(lookup, MISSING_OR_CORRUPT,
                                         "request metadata does not match aligned events",
                                         int(source_epoch)))
            continue

        outcome, error = _parse_outcome(target, lookup, K)
        if error:
            exclusions.append(_exclusion(lookup, MISSING_OR_CORRUPT, error, int(source_epoch)))
            continue
        lookup_allocation = lookup.get("allocation", lookup.get("logged_allocation"))
        rankings, allocation, error = _parse_rankings(
            prediction_events, K, R, lookup_allocation)
        if error:
            exclusions.append(_exclusion(lookup, MISSING_OR_CORRUPT, error, int(source_epoch)))
            continue
        k, token, lookup_key = outcome
        candidates = rankings[k]
        reproduced_hit = token in candidates[:allocation[k]]
        if reproduced_hit != observed_hit:
            exclusions.append(_exclusion(
                lookup, MISSING_OR_CORRUPT,
                REPLAY_DISAGREEMENT_DETAIL, int(source_epoch)))
            continue
        records.append(TraceRound(
            request_id=request_id, k=k, recovery_token=token, candidates=candidates,
            alignment="aligned_events", seq_id=lookup["seq_id"],
            spec_round=int(source_round), cache_epoch=None,
            source_verification_round=int(source_round),
            source_cache_epoch=int(source_epoch), logged_allocation=allocation,
            observed_eligible_hit=observed_hit,
            lookup_spec_round=int(lookup["spec_round"]), lookup_key=lookup_key,
            prompt_hash=metadata.prompt_hash, dataset=metadata.dataset,
            dataset_row=metadata.dataset_row, split=metadata.split,
        ))

    for event in lifecycle_events:
        if id(event) in handled_lifecycle:
            continue
        reason = _normalize_reason(event.get("action"))
        exclusions.append(_exclusion(event, reason or MISSING_OR_CORRUPT,
                                     "lifecycle exclusion" if reason else "unknown lifecycle action"))

    # Unmatched verification evidence is unknown, never an inferred miss.
    for key, target_events in targets.items():
        if key not in referenced_targets and key not in lifecycle_by_source:
            exclusions.append(_exclusion(target_events[0], MISSING_OR_CORRUPT,
                                         "target verification has no aligned lookup"))
    return ReplayTrace(
        tuple(records), tuple(exclusions), "aligned_events",
        request_metadata=tuple(sorted(
            request_by_seq.values(), key=lambda item: str(item.seq_id))),
        schema_version=schema_version, run_id=run_id,
    )


def _coerce_paths(paths: Path | str | Sequence[Path | str]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        result = [Path(paths)]
    else:
        result = [Path(path) for path in paths]
    if not result:
        raise ValueError("need at least one trace path")
    return result


def _load_jsonl(paths: Path | str | Sequence[Path | str]):
    rows: list[tuple[Path, int, dict[str, Any]]] = []
    for path in _coerce_paths(paths):
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: record must be an object")
            rows.append((path, line_number, row))
    if not rows:
        raise ValueError("empty trace")
    return rows


def load_trace(paths: Path | str | Sequence[Path | str], K: int, R: int) -> ReplayTrace:
    if not 1 <= K <= 10000 or not 1 <= R:
        raise ValueError("invalid K/R")
    located_rows = _load_jsonl(paths)
    rows = [row for _, _, row in located_rows]
    event_rows = [_event_type(row) is not None for row in rows]
    if any(event_rows) and not all(event_rows):
        raise ValueError("cannot mix aligned events and legacy merged records")
    if all(event_rows):
        return align_events(rows, K, R)

    records = []
    for path, line_number, row in located_rows:
        where = f"{path}:{line_number}"
        if row.get("alignment") != "unaligned":
            raise ValueError(f"{where}: legacy merged record must be labeled alignment='unaligned'")
        request_id, k, token, ranked = (row.get("request_id"), row.get("k"),
                                        row.get("recovery_token"), row.get("candidates"))
        if not isinstance(request_id, str) or not request_id:
            raise ValueError(f"{where}: missing request_id")
        if not _is_int(k) or not 0 <= k <= K:
            raise ValueError(f"{where}: invalid accepted length")
        if not _is_int(token) or token < 0:
            raise ValueError(f"{where}: invalid token ID")
        if (not isinstance(ranked, list) or len(ranked) < R or
                any(not _is_int(value) or value < 0 for value in ranked[:R]) or
                len(set(ranked[:R])) != R):
            raise ValueError(f"{where}: rankings must contain at least R distinct token IDs")
        records.append(TraceRound(request_id, int(k), int(token),
                                  tuple(int(value) for value in ranked[:R]), "unaligned"))
    return ReplayTrace(tuple(records), (), "unaligned")


def load_records(paths: Path | str | Sequence[Path | str], K: int, R: int) -> list[TraceRound]:
    """Compatibility entry point returning records from ``load_trace``."""
    return list(load_trace(paths, K, R).records)


def validate_logged_outcomes(records: Sequence[TraceRound]) -> None:
    """Require aligned records to reproduce their observed eligible hit or miss."""
    for record in records:
        if record.alignment != "aligned_events":
            continue
        if (record.observed_eligible_hit is None or len(record.logged_allocation) <= record.k or
                not 0 <= record.logged_allocation[record.k] <= len(record.candidates)):
            raise ValueError("aligned record lacks logged allocation evidence")
        expected = record.recovery_token in record.candidates[:record.logged_allocation[record.k]]
        if expected != record.observed_eligible_hit:
            raise ValueError("logged allocation does not reproduce observed_hit")


def grouped_split(records: Sequence[TraceRound], test_fraction=.25, seed=17):
    if not 0 < test_fraction < 1:
        raise ValueError("test fraction must be (0,1)")
    requests = sorted({record.request_id for record in records})
    if len(requests) < 2:
        raise ValueError("at least two requests required")
    rng = np.random.default_rng(seed)
    rng.shuffle(requests)
    count = max(1, min(len(requests) - 1, round(test_fraction * len(requests))))
    test_ids = set(requests[:count])
    return ([record for record in records if record.request_id not in test_ids],
            [record for record in records if record.request_id in test_ids])


def prompt_disjoint_split(records: Sequence[TraceRound], test_fraction=.25, seed=17):
    """Group by mapped prompt hash and assert no prompt leakage across the split."""
    if not 0 < test_fraction < 1:
        raise ValueError("test fraction must be (0,1)")
    if not records or any(not record.prompt_hash for record in records):
        raise ValueError("every record must have request_created prompt metadata")
    hashes = sorted({record.prompt_hash for record in records})
    if len(hashes) < 2:
        raise ValueError("at least two prompt hashes required")
    rng = np.random.default_rng(seed)
    rng.shuffle(hashes)
    count = max(1, min(len(hashes) - 1, round(test_fraction * len(hashes))))
    test_hashes = set(hashes[:count])
    train = [record for record in records if record.prompt_hash not in test_hashes]
    test = [record for record in records if record.prompt_hash in test_hashes]
    if {record.prompt_hash for record in train} & {record.prompt_hash for record in test}:
        raise RuntimeError("prompt hash leakage across split")
    return train, test


def gain_matrix(records: Sequence[TraceRound], K: int, R: int) -> np.ndarray:
    if not records:
        raise ValueError("need records")
    validate_logged_outcomes(records)
    gains = np.zeros((K + 1, R), dtype=float)
    for record in records:
        if not 0 <= record.k <= K or len(record.candidates) < R:
            raise ValueError("invalid trace for selected K/R")
        try:
            rank = record.candidates[:R].index(record.recovery_token)
        except ValueError:
            continue
        gains[record.k, rank] += 1
    return gains / len(records)


def coverage(records: Sequence[TraceRound], F: Sequence[int]):
    F = np.asarray(F, dtype=int)
    if not records:
        raise ValueError("need records")
    if len(F) == 0 or len(F) <= max(record.k for record in records):
        raise ValueError("invalid F")
    if any(f < 0 for f in F) or any(F[record.k] > len(record.candidates) for record in records):
        raise ValueError("allocation is outside recorded candidate depth")
    return np.asarray([
        int(record.recovery_token in record.candidates[:int(F[record.k])])
        for record in records
    ], dtype=float)


def solve_prefix(gains: np.ndarray, M: int) -> tuple[np.ndarray, float]:
    """Fixed-budget exact DP when each k has exactly R recorded candidate ranks."""
    gains = np.asarray(gains, dtype=float)
    if (gains.ndim != 2 or gains.shape[0] < 2 or gains.shape[1] < 1 or
            not np.isfinite(gains).all() or (gains < 0).any()):
        raise ValueError("bad gains")
    if not isinstance(M, int) or isinstance(M, bool) or not 0 <= M <= gains.size:
        raise ValueError("bad M")
    capacities = np.full(gains.shape[0], gains.shape[1], dtype=int)
    return exact_budget_prefix_dp(gains, capacities, M)


def validate_replay_policy(
    name: str, allocation: Sequence[int], K: int, R: int, M: int,
) -> np.ndarray:
    values = np.asarray(allocation)
    if (values.shape != (K + 1,) or not np.issubdtype(values.dtype, np.integer) or
            np.any(values < 0)):
        raise ValueError(f"{name} must contain K+1 nonnegative integers")
    values = values.astype(int, copy=False)
    if int(values.sum()) != M:
        raise ValueError(f"{name} must sum to M={M}")
    if np.any(values > R):
        raise ValueError(f"R={R} is insufficient for {name}")
    return values


def require_clean_calibration(
    trace: ReplayTrace,
    allow_disagreements: bool = False,
    allow_unvalidated_legacy: bool = False,
) -> None:
    if trace.alignment != "aligned_events":
        if not allow_unvalidated_legacy:
            raise ValueError(
                "formal calibration requires aligned engine events with logged-policy "
                "reproduction evidence; use --allow-unvalidated-legacy only for exploration")
        return
    count = trace.replay_disagreement_count
    if count and not allow_disagreements:
        raise ValueError(
            f"calibration blocked by {count} unexplained logged-policy replay "
            "disagreement(s); use --allow-replay-disagreements only for exploratory output")


def evaluate_policies(
    train: Sequence[TraceRound],
    test: Sequence[TraceRound],
    K: int,
    R: int,
    M: int,
    geometric: Sequence[int] = DEFAULT_GEOMETRIC,
    static_dp: Sequence[int] = DEFAULT_STATIC_DP,
) -> list[dict[str, Any]]:
    empirical, _ = solve_prefix(gain_matrix(train, K, R), M)
    allocations = {
        "uniform": validate_replay_policy(
            "uniform",
            [M // (K + 1) + (k < M % (K + 1)) for k in range(K + 1)],
            K, R, M),
        "geometric": validate_replay_policy("geometric", geometric, K, R, M),
        "static_dp": validate_replay_policy("static_dp", static_dp, K, R, M),
        "empirical_prefix_dp": validate_replay_policy(
            "empirical_prefix_dp", empirical, K, R, M),
    }
    return [
        {
            "policy": name,
            "allocation": json.dumps(allocation.tolist()),
            "calibration_hit": round(float(coverage(train, allocation).mean()), 6),
            "heldout_hit": round(float(coverage(test, allocation).mean()), 6),
        }
        for name, allocation in allocations.items()
    ]


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path, nargs="+",
                        help="one or more target/draft JSONL event streams")
    parser.add_argument("--K", type=int, default=7)
    parser.add_argument("--R", type=int, default=24,
                        help="maximum candidate ranking depth available per outcome")
    parser.add_argument("--M", type=int, default=24)
    parser.add_argument("--geometric", type=int, nargs="+",
                        default=list(DEFAULT_GEOMETRIC))
    parser.add_argument("--static-dp", type=int, nargs="+",
                        default=list(DEFAULT_STATIC_DP))
    parser.add_argument(
        "--allow-replay-disagreements", action="store_true",
        help="emit exploratory output despite logged-policy replay disagreements")
    parser.add_argument(
        "--allow-unvalidated-legacy", action="store_true",
        help="emit exploratory output for unaligned rows without reproduction evidence")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, default=Path("trace_results.csv"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    trace = load_trace(args.jsonl, args.K, args.R)
    require_clean_calibration(
        trace, args.allow_replay_disagreements, args.allow_unvalidated_legacy)
    if not trace.records:
        raise ValueError("no aligned eligible rounds remain after exclusions")
    validate_logged_outcomes(trace.records)
    if trace.alignment == "aligned_events":
        train, test = prompt_disjoint_split(trace.records, seed=args.seed)
        split_unit = "prompt_hash"
    else:
        train, test = grouped_split(trace.records, seed=args.seed)
        split_unit = "request_id"
    rows = evaluate_policies(
        train, test, args.K, args.R, args.M,
        geometric=args.geometric, static_dp=args.static_dp)
    common = dict(
        train_rounds=len(train), test_rounds=len(test), alignment=trace.alignment,
        split_unit=split_unit, target_informed_bounds=trace.target_informed_bounds,
        result_provenance=trace.result_provenance,
        schema_version=trace.schema_version, run_id=trace.run_id,
        exclusion_counts=json.dumps(trace.exclusion_counts, sort_keys=True),
        replay_disagreement_count=trace.replay_disagreement_count,
        calibration_status=(
            "unavailable_unaligned_legacy_exploratory"
            if trace.alignment != "aligned_events" else
            "validated_zero_replay_disagreements"
            if trace.replay_disagreement_count == 0
            else "exploratory_override_with_replay_disagreements"),
        ranking_semantics="recorded_extended_ranking",
        counterfactual_tie_limitation=COUNTERFACTUAL_TIE_LIMITATION,
    )
    rows = [{**row, **common} for row in rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
