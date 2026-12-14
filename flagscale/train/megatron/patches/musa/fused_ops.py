# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused Triton ops and native-torch fallbacks for MUSA.

- ``apply_musa_hadamard_patch``: native-torch fast Walsh-Hadamard transform for
  the DSA indexer (replaces CUDA-only ``fast_hadamard_transform``).
- ``apply_musa_triton_swiglu_patch``: fused Triton ``swiglu`` / ``swiglu_back``
  (and optional ``weighted_swiglu`` / ``weighted_swiglu_back``) for Megatron.
- ``apply_musa_fused_attn_output_gate_patch``: fused Triton kernel for
  ``Attention._apply_output_gate``.
"""

import os

import torch

_SWIGLU_PATCHED = False
_OUT_GATE_PATCHED = False

_SWIGLU_BLOCK = 1024
_GATE_BLOCK = 2048


def _is_rank_0():
    return int(os.environ.get("RANK", "0")) == 0


# ---------------------------------------------------------------------------
# Native-torch Walsh-Hadamard transform (DSA indexer)
# ---------------------------------------------------------------------------


def _native_hadamard_transform(x, scale=1.0):
    """Native-torch fast Walsh-Hadamard transform along the last dim."""
    orig_dtype = x.dtype
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, f"hadamard transform requires a power-of-two last dim, got {n}"
    y = x.float().contiguous()
    h = 1
    while h < n:
        y = y.view(*y.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2)
        y = y.reshape(*y.shape[:-3], n)
        h *= 2
    return (y * scale).to(orig_dtype)


def apply_musa_hadamard_patch():
    """Provide a native Hadamard transform for the DSA indexer on MUSA."""
    try:
        import megatron.core.transformer.experimental_attention_variant.dsa as dsa
    except Exception:
        return

    if getattr(dsa, "hadamard_transform", None) is None:
        dsa.hadamard_transform = _native_hadamard_transform
        if _is_rank_0():
            print(
                "[FlagScale][MUSA] Patched DSA indexer hadamard_transform with native-torch FWHT.",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Fused Triton SwiGLU & Attention output gate
# ---------------------------------------------------------------------------

try:
    import triton as _triton
    import triton.language as tl

    @_triton.jit
    def _swiglu_fwd_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n_cols
        a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        out = a * tl.sigmoid(a) * b
        tl.store(out_ptr + row * n_cols + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @_triton.jit
    def _swiglu_bwd_kernel(g_ptr, x_ptr, dx_ptr, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n_cols
        g = tl.load(g_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(a)
        da = g * s * (1 + a * (1 - s)) * b
        db = g * a * s
        dt = dx_ptr.dtype.element_ty
        tl.store(dx_ptr + row * 2 * n_cols + cols, da.to(dt), mask=mask)
        tl.store(dx_ptr + row * 2 * n_cols + n_cols + cols, db.to(dt), mask=mask)

    @_triton.jit
    def _wswiglu_fwd_kernel(x_ptr, w_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + row).to(tl.float32)
        out = a * tl.sigmoid(a) * b * w
        tl.store(out_ptr + row * n_cols + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @_triton.jit
    def _wswiglu_bwd_kernel(g_ptr, x_ptr, w_ptr, dx_ptr, dw_ptr, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        g = tl.load(g_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + row).to(tl.float32)
        s = tl.sigmoid(a)
        gw = g * w
        da = gw * s * (1 + a * (1 - s)) * b
        db = gw * a * s
        dt = dx_ptr.dtype.element_ty
        tl.store(dx_ptr + row * 2 * n_cols + cols, da.to(dt), mask=mask)
        tl.store(dx_ptr + row * 2 * n_cols + n_cols + cols, db.to(dt), mask=mask)
        dw = tl.sum(a * s * b * g, axis=0)
        tl.store(dw_ptr + row, dw.to(dw_ptr.dtype.element_ty))

    @_triton.jit
    def _attn_out_gate_fwd(x_ptr, g_ptr, y_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        off = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = off < N
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(g)
        tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=m)

    @_triton.jit
    def _attn_out_gate_bwd(dy_ptr, x_ptr, g_ptr, dx_ptr, dg_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        off = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = off < N
        dy = tl.load(dy_ptr + off, mask=m, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        dx = dy * s
        dg = dy * x * s * (1.0 - s)
        tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=m)
        tl.store(dg_ptr + off, dg.to(dg_ptr.dtype.element_ty), mask=m)
except Exception:
    _triton = None


def triton_swiglu(y):
    """``silu(y[..., :n]) * y[..., n:]`` with n = y.shape[-1] // 2."""
    y = y.contiguous()
    n = y.shape[-1] // 2
    rows = y.numel() // y.shape[-1]
    out = torch.empty(*y.shape[:-1], n, dtype=y.dtype, device=y.device)
    if rows:
        _swiglu_fwd_kernel[(rows, _triton.cdiv(n, _SWIGLU_BLOCK))](
            y, out, n, BLOCK=_SWIGLU_BLOCK
        )
    return out


def triton_swiglu_back(g, y):
    """Gradient of ``triton_swiglu`` w.r.t. y, matching Megatron's swiglu_back."""
    g, y = g.contiguous(), y.contiguous()
    n = y.shape[-1] // 2
    rows = y.numel() // y.shape[-1]
    dx = torch.empty_like(y)
    if rows:
        _swiglu_bwd_kernel[(rows, _triton.cdiv(n, _SWIGLU_BLOCK))](
            g, y, dx, n, BLOCK=_SWIGLU_BLOCK
        )
    return dx


def triton_weighted_swiglu(y, weights):
    """``swiglu(y) * weights`` (weights [..., 1]) in one pass, fp32 math."""
    y = y.contiguous()
    n = y.shape[-1] // 2
    rows = y.numel() // y.shape[-1]
    assert weights.numel() == rows
    out = torch.empty(*y.shape[:-1], n, dtype=y.dtype, device=y.device)
    if rows:
        _wswiglu_fwd_kernel[(rows,)](
            y, weights.contiguous(), out, n, BLOCK=_triton.next_power_of_2(n)
        )
    return out


def triton_weighted_swiglu_back(g, y, weights):
    """(dy, dweights) of ``triton_weighted_swiglu``."""
    g, y, weights = g.contiguous(), y.contiguous(), weights.contiguous()
    n = y.shape[-1] // 2
    rows = y.numel() // y.shape[-1]
    dx = torch.empty_like(y)
    dw = torch.empty_like(weights)
    if rows:
        _wswiglu_bwd_kernel[(rows,)](
            g, y, weights, dx, dw, n, BLOCK=_triton.next_power_of_2(n)
        )
    return dx, dw


def apply_musa_triton_swiglu_patch(weighted: bool = False):
    """Route Megatron's SwiGLU (and optionally weighted SwiGLU) through Triton. Idempotent."""
    global _SWIGLU_PATCHED
    if _SWIGLU_PATCHED or _triton is None:
        return
    import megatron.core.fusions.fused_bias_swiglu as fbs

    fbs.swiglu = triton_swiglu
    fbs.swiglu_back = triton_swiglu_back
    if weighted:
        fbs.weighted_swiglu = triton_weighted_swiglu
        fbs.weighted_swiglu_back = triton_weighted_swiglu_back
    _SWIGLU_PATCHED = True
    if _is_rank_0():
        extra = " + weighted_swiglu" if weighted else ""
        print(
            f"[FlagScale][MUSA] Patched Megatron swiglu{extra} with fused Triton kernels.",
            flush=True,
        )


def apply_musa_fused_attn_output_gate_patch():
    """Replace ``Attention._apply_output_gate`` with a fused Triton kernel. Idempotent."""
    global _OUT_GATE_PATCHED
    if _OUT_GATE_PATCHED or _triton is None:
        return

    from megatron.core.transformer.attention import Attention

    class _FusedAttnOutputGate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, gate):
            orig_gate_shape = gate.shape
            x_c = x.contiguous()
            g_c = gate.contiguous().view(x_c.shape)
            y = torch.empty_like(x_c)
            n = x_c.numel()
            _attn_out_gate_fwd[(_triton.cdiv(n, _GATE_BLOCK),)](
                x_c, g_c, y, n, BLOCK=_GATE_BLOCK, num_warps=8
            )
            ctx.save_for_backward(x_c, g_c)
            ctx.orig_gate_shape = orig_gate_shape
            return y

        @staticmethod
        def backward(ctx, dy):
            x_c, g_c = ctx.saved_tensors
            dy_c = dy.contiguous()
            dx = torch.empty_like(x_c)
            dg = torch.empty_like(g_c)
            n = x_c.numel()
            _attn_out_gate_bwd[(_triton.cdiv(n, _GATE_BLOCK),)](
                dy_c, x_c, g_c, dx, dg, n, BLOCK=_GATE_BLOCK, num_warps=8
            )
            return dx, dg.view(ctx.orig_gate_shape)

    def _apply_output_gate_fused(self, x, gate):
        return _FusedAttnOutputGate.apply(x, gate)

    Attention._apply_output_gate = _apply_output_gate_fused
    _OUT_GATE_PATCHED = True
    if _is_rank_0():
        print("[FlagScale][MUSA] Fused Attention._apply_output_gate with Triton.", flush=True)
