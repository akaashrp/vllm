# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Survival tables for the remaining-decode target of running requests.

A table holds, per prompt-length bin, the sorted total output lengths of the
calibration outputs of one model. The remaining-length target of a request that
has generated ``g`` tokens is a quantile of the total lengths that are strictly
greater than ``g`` (the survivors), conditioned on the prompt-length bin (backed
off to the model level when a cell has too little support) or on the model only.
Bins, support minimum and quantile semantics match
``scripts/cloud/reports/reserve-tail-20260916/evaluate_tail.py``.

Modes (per engine, i.e. per model):
  off             keep prediction + adaptive reserve (the current rule);
  running_all     every running request whose prefill is complete uses the
                  survival quantile (``cal_prompt_q50`` / ``cal_model_q50``);
  exhausted_only  switch only once the current rule says <= 1 token remains.
Waiting requests and probes always keep prediction + reserve.
"""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from pathlib import Path
from typing import Optional, Sequence

REMAINING_LENGTH_SCHEMA_VERSION = 1
PROMPT_BIN_EDGES: tuple[int, ...] = (0, 128, 512, 2048, 8192, 32768, 10**9)
DEFAULT_MIN_SUPPORT = 8
DEFAULT_QUANTILE = 0.5
MODEL_LEVEL_KEY = "all"
MODES = ("off", "running_all", "exhausted_only")
CONDITIONINGS = ("model", "prompt_bin")
RULE_CURRENT = "current"


def prompt_bin(num_prompt_tokens: int, edges: Sequence[int] = PROMPT_BIN_EDGES) -> int:
    return bisect_right(edges, int(num_prompt_tokens)) - 1


def rule_name(mode: str, quantile: float, conditioning: str) -> str:
    """Label of one engine's rule, e.g. ``running_all_prompt_bin_q50``."""
    if mode not in MODES:
        raise ValueError(f"remaining-length mode must be one of {MODES}, got {mode!r}")
    if conditioning not in CONDITIONINGS:
        raise ValueError(
            f"remaining-length conditioning must be one of {CONDITIONINGS}, got {conditioning!r}"
        )
    if mode == "off":
        return RULE_CURRENT
    return f"{mode}_{conditioning}_q{int(round(float(quantile) * 100))}"


def _linear_quantile(values: Sequence[int], quantile: float) -> float:
    """numpy.quantile(values, q) with the default linear interpolation."""
    n = len(values)
    position = float(quantile) * (n - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, n - 1)
    fraction = position - lower
    return float(values[lower]) + fraction * (float(values[upper]) - float(values[lower]))


class RemainingLengthTable:
    """Sorted total lengths per prompt bin plus a model-level back-off level."""

    def __init__(
        self,
        *,
        model: str,
        bins: dict[str, list[int]],
        prompt_bin_edges: Sequence[int] = PROMPT_BIN_EDGES,
        min_support: int = DEFAULT_MIN_SUPPORT,
        cap: Optional[int] = None,
        sha256: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        if MODEL_LEVEL_KEY not in bins:
            raise ValueError("remaining-length table requires the model-level 'all' bin")
        self.model = str(model)
        self.prompt_bin_edges = tuple(int(edge) for edge in prompt_bin_edges)
        self.min_support = int(min_support)
        self.cap = None if cap is None else int(cap)
        self.sha256 = sha256
        self.metadata = dict(metadata or {})
        self._bins: dict[str, list[int]] = {}
        for key, values in bins.items():
            ordered = [int(value) for value in values]
            if ordered != sorted(ordered):
                raise ValueError(f"remaining-length bin {key!r} is not sorted")
            self._bins[str(key)] = ordered

    @classmethod
    def load(cls, path: str | Path) -> "RemainingLengthTable":
        raw = Path(path).read_bytes()
        payload = json.loads(raw)
        if payload.get("schema_version") != REMAINING_LENGTH_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported remaining-length table schema {payload.get('schema_version')!r}"
            )
        return cls(
            model=payload["model"],
            bins=payload["bins"],
            prompt_bin_edges=payload.get("prompt_bin_edges", PROMPT_BIN_EDGES),
            min_support=payload.get("min_support", DEFAULT_MIN_SUPPORT),
            cap=payload.get("cap"),
            sha256=hashlib.sha256(raw).hexdigest(),
            metadata={k: v for k, v in payload.items() if k != "bins"},
        )

    def to_payload(self) -> dict:
        return {
            "schema_version": REMAINING_LENGTH_SCHEMA_VERSION,
            "model": self.model,
            "prompt_bin_edges": list(self.prompt_bin_edges),
            "min_support": self.min_support,
            "cap": self.cap,
            **{k: v for k, v in self.metadata.items()
               if k not in ("schema_version", "model", "prompt_bin_edges", "min_support", "cap")},
            "bins": {key: list(values) for key, values in self._bins.items()},
        }

    def support(self, key: str, generated: int = -1) -> int:
        values = self._bins.get(key)
        if values is None:
            return 0
        return len(values) - bisect_right(values, int(generated))

    def _levels(self, num_prompt_tokens: int, conditioning: str) -> tuple[str, ...]:
        if conditioning == "model":
            return (MODEL_LEVEL_KEY,)
        if conditioning == "prompt_bin":
            return (str(prompt_bin(num_prompt_tokens, self.prompt_bin_edges)), MODEL_LEVEL_KEY)
        raise ValueError(
            f"remaining-length conditioning must be one of {CONDITIONINGS}, got {conditioning!r}"
        )

    def survival_quantile(
        self,
        *,
        generated: int,
        quantile: float,
        num_prompt_tokens: int,
        conditioning: str = "prompt_bin",
    ) -> Optional[int]:
        """Quantile of total length among lengths strictly greater than ``generated``.

        ``prompt_bin`` conditioning backs off from the prompt bin to the model
        level; returns None when no level has ``min_support`` survivors.
        """
        for key in self._levels(num_prompt_tokens, conditioning):
            values = self._bins.get(key)
            if values is None:
                continue
            start = bisect_right(values, int(generated))
            tail = values[start:]
            if len(tail) < self.min_support:
                continue
            return int(math.ceil(_linear_quantile(tail, quantile)))
        return None

    def unconditional_quantile(
        self,
        *,
        quantile: float,
        num_prompt_tokens: int,
        conditioning: str = "prompt_bin",
    ) -> Optional[int]:
        """Quantile of total length over every calibration output of the level."""
        return self.survival_quantile(
            generated=-1,
            quantile=quantile,
            num_prompt_tokens=num_prompt_tokens,
            conditioning=conditioning,
        )


def remaining_length_target(
    table: RemainingLengthTable,
    *,
    mode: str,
    quantile: float,
    conditioning: str,
    current_target: int,
    num_output_processed_tokens: int,
    num_prompt_tokens: int,
    max_target: int,
) -> int:
    """Target of a running request whose prefill is complete, under ``mode``.

    ``running_all`` replaces ``current_target`` by the survival quantile of total
    length given the tokens generated so far; ``exhausted_only`` does so only
    once ``current_target`` leaves <= 1 token. The result is never below
    ``processed + 1`` and never above ``max_target`` (the request's own
    completion cap and the decode budget); without table support the current
    target is kept.
    """
    if mode == "off":
        return int(current_target)
    if mode not in MODES:
        raise ValueError(f"remaining-length mode must be one of {MODES}, got {mode!r}")
    generated = int(num_output_processed_tokens)
    if mode == "exhausted_only" and int(current_target) - generated > 1:
        return int(current_target)
    total = table.survival_quantile(
        generated=generated,
        quantile=quantile,
        num_prompt_tokens=int(num_prompt_tokens),
        conditioning=conditioning,
    )
    if total is None:
        return int(current_target)
    return min(max(int(total), generated + 1), int(max_target))
