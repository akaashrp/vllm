# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from copy import deepcopy

import torch

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
    YaRNScalingRotaryEmbedding,
)
from vllm.model_executor.models.llama import LlamaAttention
from vllm.transformers_utils.configs.mistral import adapt_config_dict


MINISTRAL3_CONFIG = {
    "dim": 3072,
    "n_layers": 26,
    "head_dim": 128,
    "hidden_dim": 9216,
    "n_heads": 32,
    "n_kv_heads": 8,
    "rope_theta": 1_000_000.0,
    "norm_eps": 1e-5,
    "vocab_size": 131072,
    "tied_embeddings": True,
    "max_position_embeddings": 262144,
    "llama_4_scaling": {
        "original_max_position_embeddings": 16384,
        "beta": 0.1,
    },
    "yarn": {
        "original_max_position_embeddings": 16384,
        "factor": 16,
        "apply_scale": False,
        "beta": 32,
        "alpha": 1,
    },
    "vision_encoder": {
        "hidden_size": 1024,
        "image_size": 1540,
        "patch_size": 14,
    },
}


def test_ministral3_mistral_config_preserves_scaling_policy():
    config = adapt_config_dict(deepcopy(MINISTRAL3_CONFIG))

    assert config.architectures == ["PixtralForConditionalGeneration"]
    assert config.text_config.rope_theta == 1_000_000.0
    assert config.text_config.rope_scaling == {
        "rope_type": "yarn",
        "mscale_all_dim": 1,
        "original_max_position_embeddings": 16384,
        "factor": 16,
        "apply_yarn_scaling": False,
        "beta_fast": 32,
        "beta_slow": 1,
    }
    assert config.text_config.llama_4_scaling == {
        "original_max_position_embeddings": 16384,
        "beta": 0.1,
    }


def test_ministral3_disables_yarn_magnitude_scaling():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        rope = YaRNScalingRotaryEmbedding(
            head_size=8,
            rotary_dim=8,
            max_position_embeddings=16,
            base=10_000,
            is_neox_style=True,
            scaling_factor=16,
            dtype=torch.float32,
            apply_yarn_scaling=False,
        )

    assert rope.mscale == 1.0


def test_ministral3_llama4_query_scale_changes_after_native_context():
    attention = LlamaAttention.__new__(LlamaAttention)
    object.__setattr__(
        attention,
        "llama_4_scaling_original_max_position_embeddings",
        16384,
    )
    object.__setattr__(attention, "llama_4_scaling_beta", 0.1)
    positions = torch.tensor([0, 16383, 16384, 32768], dtype=torch.float32)

    actual = attention._get_llama_4_attn_scale(positions).squeeze(-1)
    expected = torch.tensor(
        [
            1.0,
            1.0,
            1.0 + 0.1 * math.log(2),
            1.0 + 0.1 * math.log(3),
        ],
        dtype=torch.float32,
    )

    torch.testing.assert_close(actual, expected)
