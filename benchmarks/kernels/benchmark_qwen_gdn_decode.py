# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark an ordinary-decode prototype using the fused Qwen GDN kernel.

The CUDA op available in vLLM 0.28 is exposed for speculative MTP decode.  A
one-token-per-request invocation has the same post-convolution recurrence and
gated-RMSNorm work as ordinary decode, so this benchmark uses that invocation
as a prototype and compares it with the production Triton recurrence plus
Triton gated-RMSNorm chain.

This deliberately excludes projection, interleaved-layout unpacking, causal
convolution, scheduling, and serving overhead.  It answers only whether an
ordinary post-convolution fused kernel is promising at the checkpoint's Qwen
shape (H=16, HV=32, K=V=128, 27 GDN layers).  CUDA-graph results are the
production-relevant kernel decision metric; eager results are attribution.

Example:
    python benchmarks/kernels/benchmark_qwen_gdn_decode.py \
        --tokens 1 8 32 128 --modes eager graph --layers 27 --out result.json
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch

from vllm.triton_utils import triton

NUM_KEY_HEADS = 16
NUM_VALUE_HEADS = 32
HEAD_K_DIM = 128
HEAD_V_DIM = 128
NUM_GDN_LAYERS = 27
NORM_EPS = 1e-6
DTYPE = torch.bfloat16
MIN_GRAPH_GEOMEAN_SPEEDUP_PCT = 2.0
MAX_GRAPH_CELL_REGRESSION_PCT = 2.0


class Inputs:
    def __init__(self, num_tokens: int, state_dtype: torch.dtype) -> None:
        torch.manual_seed(0)
        device = "cuda"
        qkv_dim = 2 * NUM_KEY_HEADS * HEAD_K_DIM + NUM_VALUE_HEADS * HEAD_V_DIM
        self.num_tokens = num_tokens
        self.state_dtype = state_dtype
        self.mixed_qkv = 0.1 * torch.randn(
            num_tokens, qkv_dim, device=device, dtype=DTYPE
        )
        self.a = 0.1 * torch.randn(
            num_tokens, NUM_VALUE_HEADS, device=device, dtype=DTYPE
        )
        self.b = 0.1 * torch.randn_like(self.a)
        self.a_log = 0.1 * torch.randn(
            NUM_VALUE_HEADS, device=device, dtype=torch.float32
        )
        self.dt_bias = 0.1 * torch.randn(
            NUM_VALUE_HEADS, device=device, dtype=torch.float32
        )
        # Slot zero is NULL_BLOCK_ID and is skipped by the CUDA kernel.
        self.state_indices = torch.arange(
            1, num_tokens + 1, device=device, dtype=torch.int32
        )
        self.mtp_state_indices = self.state_indices.unsqueeze(1)
        self.cu_seqlens = torch.arange(num_tokens + 1, device=device, dtype=torch.int32)
        self.num_accepted_tokens = torch.ones(
            num_tokens, device=device, dtype=torch.int32
        )
        self.state = 0.01 * torch.randn(
            num_tokens + 1,
            NUM_VALUE_HEADS,
            HEAD_V_DIM,
            HEAD_K_DIM,
            device=device,
            dtype=state_dtype,
        )
        self.output_gate = 0.1 * torch.randn(
            num_tokens,
            NUM_VALUE_HEADS,
            HEAD_V_DIM,
            device=device,
            dtype=DTYPE,
        )
        self.norm_weight = torch.randn(HEAD_V_DIM, device=device, dtype=DTYPE)
        self.core_out = torch.empty(
            num_tokens,
            1,
            NUM_VALUE_HEADS,
            HEAD_V_DIM,
            device=device,
            dtype=DTYPE,
        )
        self.out = torch.empty(
            num_tokens,
            NUM_VALUE_HEADS,
            HEAD_V_DIM,
            device=device,
            dtype=DTYPE,
        )

    def state_bytes(self) -> int:
        """Bytes read plus written for the recurrent state."""
        return (
            self.num_tokens
            * NUM_VALUE_HEADS
            * HEAD_V_DIM
            * HEAD_K_DIM
            * self.state.element_size()
            * 2
        )


def triton_chain(inp: Inputs) -> None:
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        layer_norm_fwd,
    )

    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=inp.mixed_qkv,
        a=inp.a,
        b=inp.b,
        A_log=inp.a_log,
        dt_bias=inp.dt_bias,
        scale=HEAD_K_DIM**-0.5,
        initial_state=inp.state,
        out=inp.core_out,
        ssm_state_indices=inp.state_indices,
        use_qk_l2norm_in_kernel=True,
    )
    layer_norm_fwd(
        inp.core_out.reshape(-1, HEAD_V_DIM),
        inp.norm_weight,
        None,
        NORM_EPS,
        z=inp.output_gate.reshape(-1, HEAD_V_DIM),
        out=inp.out.reshape(-1, HEAD_V_DIM),
        group_size=HEAD_V_DIM,
        norm_before_gate=True,
        is_rms_norm=True,
        activation="silu",
    )


def fused_prototype(inp: Inputs) -> None:
    from vllm import _custom_ops as ops

    ops.fused_gdn_decode_post_conv_mtp(
        mixed_qkv=inp.mixed_qkv,
        a=inp.a,
        b=inp.b,
        A_log=inp.a_log,
        dt_bias=inp.dt_bias,
        state_indices=inp.mtp_state_indices,
        cu_seqlens=inp.cu_seqlens,
        num_accepted_tokens=inp.num_accepted_tokens,
        state=inp.state,
        output_gate=inp.output_gate,
        norm_weight=inp.norm_weight,
        out=inp.out,
        scale=HEAD_K_DIM**-0.5,
        norm_eps=NORM_EPS,
    )


def _max_abs_diff(lhs: torch.Tensor, rhs: torch.Tensor) -> float:
    return float((lhs.float() - rhs.float()).abs().max().item())


def validate(num_tokens: int, state_dtype: torch.dtype) -> dict[str, float]:
    triton_inp = Inputs(num_tokens, state_dtype)
    fused_inp = Inputs(num_tokens, state_dtype)
    triton_chain(triton_inp)
    fused_prototype(fused_inp)
    torch.cuda.synchronize()
    output_max_abs = _max_abs_diff(triton_inp.out, fused_inp.out)
    state_max_abs = _max_abs_diff(triton_inp.state, fused_inp.state)
    torch.testing.assert_close(fused_inp.out, triton_inp.out, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(fused_inp.state, triton_inp.state, atol=3e-2, rtol=3e-2)
    return {
        "output_max_abs": output_max_abs,
        "state_max_abs": state_max_abs,
    }


def _bench_eager(fn, warmup: int, rep: int) -> float:
    return triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median")


def _bench_graph_layers(calls: list, warmup: int, rep: int) -> float:
    """Return per-layer milliseconds for one production-shaped graph."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for call in calls[:3]:
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for call in calls:
            call()
    total_ms = triton.testing.do_bench(
        graph.replay, warmup=warmup, rep=rep, return_mode="median"
    )
    return total_ms / len(calls)


def _measure(
    implementation: str,
    mode: str,
    num_tokens: int,
    state_dtype: torch.dtype,
    layers: int,
    warmup: int,
    rep: int,
) -> float:
    fn = triton_chain if implementation == "triton" else fused_prototype
    if mode == "eager":
        inp = Inputs(num_tokens, state_dtype)
        result = _bench_eager(functools.partial(fn, inp), warmup, rep)
    else:
        inputs = [Inputs(num_tokens, state_dtype) for _ in range(layers)]
        calls = [functools.partial(fn, inp) for inp in inputs]
        result = _bench_graph_layers(calls, warmup, rep)
        del calls, inputs
    torch.cuda.empty_cache()
    return result


def _extension_sha256() -> str:
    import vllm

    extension = Path(vllm.__file__).with_name("_C_stable_libtorch.abi3.so")
    return hashlib.sha256(extension.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 32, 128])
    parser.add_argument(
        "--modes", choices=("eager", "graph"), nargs="+", default=["eager", "graph"]
    )
    parser.add_argument("--layers", type=int, default=NUM_GDN_LAYERS)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rep", type=int, default=300)
    parser.add_argument(
        "--state-dtype", choices=("bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if not hasattr(torch.ops._C, "fused_gdn_decode_post_conv_mtp"):
        raise SystemExit("vLLM was built without the fused GDN decode kernel")
    if args.layers < 1:
        parser.error("--layers must be positive")

    import vllm

    state_dtype = getattr(torch, args.state_dtype)
    props = torch.cuda.get_device_properties(0)
    payload = {
        "benchmark": "qwen_gdn_ordinary_decode_post_conv_prototype",
        "vllm_implementation_faithful": True,
        "production_serving_timing": False,
        "scope": (
            "post-convolution recurrence plus gated RMSNorm; excludes layout "
            "unpacking, convolution, projections, scheduler, and serving"
        ),
        "prototype": ("one token per request through fused_gdn_decode_post_conv_mtp"),
        "shape": {
            "num_key_heads": NUM_KEY_HEADS,
            "num_value_heads": NUM_VALUE_HEADS,
            "key_head_dim": HEAD_K_DIM,
            "value_head_dim": HEAD_V_DIM,
            "gdn_layers": NUM_GDN_LAYERS,
        },
        "state_dtype": str(state_dtype),
        "norm_epsilon": NORM_EPS,
        "tokens": args.tokens,
        "modes": args.modes,
        "graph_layers": args.layers,
        "warmup_ms": args.warmup,
        "rep_ms": args.rep,
        "gpu": props.name,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "software": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "vllm": vllm.__version__,
        },
        "vllm_source": os.environ.get("LINEARIZATION_VLLM_SOURCE", vllm.__file__),
        "extension_sha256": _extension_sha256(),
        "records": [],
    }

    print(
        f"device={props.name} state={state_dtype} shape=H{NUM_KEY_HEADS}/"
        f"HV{NUM_VALUE_HEADS}/K{HEAD_K_DIM}/V{HEAD_V_DIM}"
    )
    print(
        f"{'mode':>6} {'tokens':>7} {'triton us':>11} {'fused us':>10} "
        f"{'speedup':>9} {'state TB/s':>11} {'saved ms/step':>14}"
    )
    for mode in args.modes:
        for num_tokens in args.tokens:
            correctness = validate(num_tokens, state_dtype)
            timings = {}
            # Balance temporal order: pair A has Triton first; pair B has the
            # fused prototype first. Each arm uses fresh, deterministic inputs.
            for role in ("triton-a", "fused-a", "fused-b", "triton-b"):
                implementation = role.split("-", 1)[0]
                timings[role] = _measure(
                    implementation,
                    mode,
                    num_tokens,
                    state_dtype,
                    args.layers,
                    args.warmup,
                    args.rep,
                )
            triton_ms = (timings["triton-a"] * timings["triton-b"]) ** 0.5
            fused_ms = (timings["fused-a"] * timings["fused-b"]) ** 0.5
            speedup = triton_ms / fused_ms
            state_bytes = Inputs(num_tokens, state_dtype).state_bytes()
            torch.cuda.empty_cache()
            bandwidth = state_bytes * 1e3 / fused_ms / 1e12
            saved_ms = (triton_ms - fused_ms) * NUM_GDN_LAYERS
            record = {
                "mode": mode,
                "tokens": num_tokens,
                "correctness": correctness,
                "timing_ms_per_layer": timings,
                "triton_geomean_us_per_layer": triton_ms * 1e3,
                "fused_geomean_us_per_layer": fused_ms * 1e3,
                "speedup_ratio": speedup,
                "speedup_pct": (speedup - 1.0) * 100.0,
                "fused_state_bandwidth_tb_s": bandwidth,
                "saved_ms_per_model_step": saved_ms,
            }
            payload["records"].append(record)
            print(
                f"{mode:>6} {num_tokens:>7} {triton_ms * 1e3:>11.2f} "
                f"{fused_ms * 1e3:>10.2f} {speedup:>8.2f}x "
                f"{bandwidth:>10.2f} {saved_ms:>14.3f}"
            )

    graph_records = [
        record for record in payload["records"] if record["mode"] == "graph"
    ]
    if graph_records:
        graph_geomean = statistics.geometric_mean(
            record["speedup_ratio"] for record in graph_records
        )
        worst_graph_ratio = min(record["speedup_ratio"] for record in graph_records)
        gates = {
            "minimum_graph_geomean_speedup": (
                (graph_geomean - 1.0) * 100.0 >= MIN_GRAPH_GEOMEAN_SPEEDUP_PCT
            ),
            "no_material_graph_cell_regression": (
                (worst_graph_ratio - 1.0) * 100.0 >= -MAX_GRAPH_CELL_REGRESSION_PCT
            ),
        }
        payload["decision"] = {
            "predeclared_thresholds": {
                "minimum_graph_geomean_speedup_pct": (MIN_GRAPH_GEOMEAN_SPEEDUP_PCT),
                "maximum_graph_cell_regression_pct": (MAX_GRAPH_CELL_REGRESSION_PCT),
            },
            "graph_geomean_speedup_ratio": graph_geomean,
            "graph_geomean_speedup_pct": (graph_geomean - 1.0) * 100.0,
            "worst_graph_cell_speedup_pct": (worst_graph_ratio - 1.0) * 100.0,
            "gates": gates,
            "implement_dedicated_ordinary_decode_entrypoint": all(gates.values()),
            "next_validation": (
                "implement a dedicated ordinary-decode entrypoint, then run "
                "compiled/CUDA-graph serving A/B"
                if all(gates.values())
                else "do not implement the ordinary fused entrypoint"
            ),
        }

    rendered = json.dumps(payload, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered)
        print(f"wrote {args.out}")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
