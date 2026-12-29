# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytest.importorskip("megatron.core")

from flagscale.models.megatron.qwen3_vl import language_transformer_block as language
from flagscale.models.megatron.qwen3_vl.vision_transformer_block import VisionTransformerBlock


class ScalingLayer(torch.nn.Module):
    def __init__(self, checkpoint_attention):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.self_attention = SimpleNamespace(checkpoint_core_attention=checkpoint_attention)
        self.calls = []

    def forward(self, hidden_states, **kwargs):
        self.calls.append(self.self_attention.checkpoint_core_attention)
        return hidden_states * self.weight, None


def _block(cls, **config):
    # Avoid distributed initialization; exercise the real block and DeepStack code on CPU.
    block = cls.__new__(cls)
    torch.nn.Module.__init__(block)
    block.config = SimpleNamespace(sequence_parallel=False, fp4=False, **config)
    block.layers = torch.nn.ModuleList([ScalingLayer(False), ScalingLayer(True)])
    return block


@pytest.mark.parametrize("fp8", [False, True])
def test_block_deepstack_and_attention_replay(monkeypatch, fp8):
    monkeypatch.setenv("FLAGSCALE_BLOCK_RECOMPUTE_CORE_ATTN", "1")
    monkeypatch.setattr(language.parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    # Preserve deferred checkpoint replay without requiring CUDA RNG or Transformer Engine.
    monkeypatch.setattr(
        language.tensor_parallel,
        "checkpoint",
        lambda fn, distribute, *args: checkpoint(fn, *args, use_reentrant=True),
    )
    monkeypatch.setattr(
        language,
        "te_checkpoint",
        lambda fn, distribute, tracker, group, *args: checkpoint(fn, *args, use_reentrant=True),
    )
    block = _block(
        language.LanguageTransformerBlock,
        fp8=fp8,
        recompute_method="block",
        recompute_num_layers=1,
        recompute_num_layers_per_stage_micro_batch=None,
        distribute_saved_activations=False,
    )
    block.num_layers_per_pipeline_rank = 2
    block.pg_collection = SimpleNamespace(tp=None)
    # FP8 skips layer 0 when its input has no gradient, shifting full recompute to layer 1.
    inputs = torch.ones(2, 1, requires_grad=not fp8)
    embeds = [torch.tensor([[v]], requires_grad=True) for v in (3.0, 5.0)]
    output = block._checkpointed_forward(
        inputs,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
        visual_pos_masks=torch.tensor([True, False]),
        deepstack_visual_embeds=embeds,
    )
    # Inject after each layer: (1 * 2 + 3) * 2 + 5; leave the nonvisual token alone.
    torch.testing.assert_close(output, torch.tensor([[15.0], [4.0]]))
    assert [layer.self_attention.checkpoint_core_attention for layer in block.layers] == [
        False,
        True,
    ]
    monkeypatch.delenv("FLAGSCALE_BLOCK_RECOMPUTE_CORE_ATTN")
    output.sum().backward()
    assert [embed.grad.item() for embed in embeds] == [2.0, 1.0]
    assert block.layers[int(fp8)].calls == [False, False]
    assert block.layers[int(not fp8)].calls == [True]
    assert [layer.self_attention.checkpoint_core_attention for layer in block.layers] == [
        False,
        True,
    ]


@pytest.mark.parametrize("backward_order", [(0, 1), (1, 0)])
def test_microbatch_checkpoint_policy_is_captured(monkeypatch, backward_order):
    monkeypatch.setenv("FLAGSCALE_BLOCK_RECOMPUTE_CORE_ATTN", "1")
    monkeypatch.setattr(language.parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        language.tensor_parallel,
        "checkpoint",
        lambda fn, distribute, *args: checkpoint(fn, *args, use_reentrant=True),
    )
    block = _block(
        language.LanguageTransformerBlock,
        fp8=False,
        recompute_method="block",
        recompute_num_layers=1,
        recompute_num_layers_per_stage_micro_batch=[[1, 0]],
        pipeline_model_parallel_size=1,
        distribute_saved_activations=False,
    )
    block.num_layers_per_pipeline_rank = 2
    block.vp_stage = None
    inputs = [torch.ones(2, 1, requires_grad=True) for _ in range(2)]
    outputs = []
    for microbatch, value in enumerate(inputs):
        block.layers[0].current_microbatch = microbatch
        outputs.append(
            block._checkpointed_forward(value, None, None, None, None, None, None, False)
        )
    # A checkpoints the first layer, B only its attention. Both forwards precede backward.
    assert block.layers[0].calls == [False, True]
    for microbatch in backward_order:
        outputs[microbatch].sum().backward()
        torch.testing.assert_close(inputs[microbatch].grad, torch.full((2, 1), 4.0))
    assert block.layers[0].calls == [False, True, False]
    assert block.layers[1].calls == [True, True]
    assert [layer.self_attention.checkpoint_core_attention for layer in block.layers] == [
        False,
        True,
    ]


def test_checkpoint_policy_restored_after_exception():
    layer = ScalingLayer(True)
    with (
        pytest.raises(RuntimeError, match="layer failed"),
        language._core_attention_checkpoint(layer, False),
    ):
        assert not layer.self_attention.checkpoint_core_attention
        raise RuntimeError("layer failed")
    assert layer.self_attention.checkpoint_core_attention


@pytest.mark.parametrize(
    "trainable, input_grad, grad_enabled, expected",
    [
        (False, False, True, False),
        (False, True, True, True),
        (True, False, True, True),
        (True, True, False, False),
    ],
)
def test_vision_checkpoint_requires_backward(trainable, input_grad, grad_enabled, expected):
    block = _block(
        VisionTransformerBlock,
        fp8=False,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        cpu_offloading=False,
    )
    block.requires_grad_(trainable)
    block.pre_process = True
    block.offload_context = nullcontext()
    block.deepstack_visual_indexes = []
    block.final_layernorm = None
    block._checkpointed_forward = Mock()
    with torch.set_grad_enabled(grad_enabled):
        block.forward(torch.ones(2, 1, requires_grad=input_grad), attention_mask=None)
    assert block._checkpointed_forward.called is expected
    assert bool(block.layers[0].calls) is not expected
