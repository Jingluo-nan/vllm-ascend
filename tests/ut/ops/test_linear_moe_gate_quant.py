# SPDX-License-Identifier: Apache-2.0
"""Tests for resolving a MoE shared-expert gate quantization config in AscendReplicatedLinear."""

import types

import pytest
import torch

import vllm_ascend.ops.linear as ascend_linear

_GATE_PREFIX = "mtp.layers.0.mlp.shared_expert_gate"


def _vllm_config(model_type: str, quant_config):
    hf_config = types.SimpleNamespace(model_type=model_type)
    return types.SimpleNamespace(
        quant_config=quant_config,
        model_config=types.SimpleNamespace(hf_config=hf_config),
    )


def _patch_current_config(monkeypatch, config):
    monkeypatch.setattr(ascend_linear, "get_current_vllm_config_or_none", lambda: config)


@pytest.mark.parametrize("model_type", ["qwen3_next", "qwen3_5_moe", "qwen3_5_mtp"])
def test_shared_expert_gate_inherits_block_quant_config(monkeypatch, model_type):
    block_quant_config = object()
    _patch_current_config(monkeypatch, _vllm_config(model_type, block_quant_config))

    resolved = ascend_linear._resolve_moe_shared_expert_gate_quant_config(_GATE_PREFIX, None)

    assert resolved is block_quant_config


def test_explicit_quant_config_is_not_overridden(monkeypatch):
    explicit = object()
    _patch_current_config(monkeypatch, _vllm_config("qwen3_5_moe", object()))

    resolved = ascend_linear._resolve_moe_shared_expert_gate_quant_config(_GATE_PREFIX, explicit)

    assert resolved is explicit


@pytest.mark.parametrize(
    "prefix",
    [
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.shared_expert_gate_proj",
        "model.layers.0.self_attn.qkv_proj",
    ],
)
def test_other_prefixes_are_not_touched(monkeypatch, prefix):
    _patch_current_config(monkeypatch, _vllm_config("qwen3_5_moe", object()))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(prefix, None) is None


@pytest.mark.parametrize("model_type", ["deepseek_v3", "qwen3_moe", "llama"])
def test_other_model_types_are_not_touched(monkeypatch, model_type):
    _patch_current_config(monkeypatch, _vllm_config(model_type, object()))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_GATE_PREFIX, None) is None


def test_without_current_vllm_config(monkeypatch):
    _patch_current_config(monkeypatch, None)

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_GATE_PREFIX, None) is None


def test_without_quant_config(monkeypatch):
    _patch_current_config(monkeypatch, _vllm_config("qwen3_5_moe", None))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_GATE_PREFIX, None) is None


def test_replicated_linear_allocates_gate_with_block_quant_config(monkeypatch):
    """The wiring: AscendReplicatedLinear hands the resolved config to the quant method."""
    block_quant_config = object()
    captured = {}

    _patch_current_config(monkeypatch, _vllm_config("qwen3_5_mtp", block_quant_config))
    monkeypatch.setattr(ascend_linear, "get_replicated_op", lambda disable_tp, prefix, owner: (None, 0, 1))

    def fake_base_init(self, input_size, output_size, skip_bias_add, params_dtype, quant_config, **kwargs):
        del skip_bias_add, kwargs
        torch.nn.Module.__init__(self)
        captured["quant_config"] = quant_config
        self.input_size = input_size
        self.output_size = output_size
        self.params_dtype = params_dtype
        self.weight_loader = lambda *args, **kw: None
        self.quant_method = types.SimpleNamespace(create_weights=lambda *args, **kw: None)

    monkeypatch.setattr(ascend_linear.AscendLinearBase, "__init__", fake_base_init)

    ascend_linear.AscendReplicatedLinear(
        input_size=8,
        output_size=1,
        bias=False,
        quant_config=None,
        prefix=_GATE_PREFIX,
    )

    assert captured["quant_config"] is block_quant_config
