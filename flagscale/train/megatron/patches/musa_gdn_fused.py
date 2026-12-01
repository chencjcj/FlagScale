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

"""GatedDeltaNet glue fusions for MUSA (opt-in).

FLAGSCALE_GDN_GVA=1
    Pass q/k with num_key_heads to fla's chunk_gated_delta_rule instead of
    repeat_interleave'ing them to num_value_heads. fla handles grouped value
    attention (HV % H == 0) natively, so this drops two [T, HV, K] copies in
    forward and the matching reductions in backward. Same math.

FLAGSCALE_GDN_FUSED_GATED_NORM=1
    ``out_norm(x) * silu(gate.float())`` (RMSNorm, optional zero-centered gamma)
    as one triton kernel per direction instead of TE RMSNorm + 4-5 fp32 eager
    passes over [T * HV, V]. Rounds once to bf16 (eager rounds the norm output
    to bf16 before the gate multiply).
"""

import os

import torch
import triton
import triton.language as tl

_PATCHED = False


@triton.jit
def _gated_rmsnorm_fwd(x, g, w, y, rstd, N, eps, ZC: tl.constexpr, D: tl.constexpr, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, D)
    m = (rows < N)[:, None]
    off = rows[:, None].to(tl.int64) * D + cols[None, :]
    b_x = tl.load(x + off, mask=m, other=0.).to(tl.float32)
    b_g = tl.load(g + off, mask=m, other=0.).to(tl.float32)
    b_w = tl.load(w + cols).to(tl.float32)
    if ZC:
        b_w += 1.0
    b_r = 1.0 / tl.sqrt(tl.sum(b_x * b_x, 1) / D + eps)
    b_y = b_x * b_r[:, None] * b_w[None, :] * (b_g * tl.sigmoid(b_g))
    tl.store(y + off, b_y.to(y.dtype.element_ty), mask=m)
    tl.store(rstd + rows, b_r, mask=rows < N)


@triton.jit
def _gated_rmsnorm_bwd(dy, x, g, w, rstd, dx, dg, dwp, N, ZC: tl.constexpr, D: tl.constexpr, BR: tl.constexpr,
                       NL: tl.constexpr):
    cols = tl.arange(0, D)
    b_w = tl.load(w + cols).to(tl.float32)
    if ZC:
        b_w += 1.0
    b_dw = tl.zeros([BR, D], dtype=tl.float32)
    for i_l in range(NL):
        rows = (tl.program_id(0) * NL + i_l) * BR + tl.arange(0, BR)
        m = (rows < N)[:, None]
        off = rows[:, None].to(tl.int64) * D + cols[None, :]
        b_dy = tl.load(dy + off, mask=m, other=0.).to(tl.float32)
        b_x = tl.load(x + off, mask=m, other=0.).to(tl.float32)
        b_g = tl.load(g + off, mask=m, other=0.).to(tl.float32)
        b_r = tl.load(rstd + rows, mask=rows < N, other=0.)
        b_sg = tl.sigmoid(b_g)
        b_s = b_g * b_sg
        b_xh = b_x * b_r[:, None]
        b_u = b_xh * b_w[None, :]
        tl.store(dg + off, (b_dy * b_u * b_sg * (1 + b_g * (1 - b_sg))).to(dg.dtype.element_ty), mask=m)
        b_du = b_dy * b_s
        b_dw += b_du * b_xh
        b_dxh = b_du * b_w[None, :]
        b_c = tl.sum(b_dxh * b_xh, 1) / D
        tl.store(dx + off, (b_r[:, None] * (b_dxh - b_xh * b_c[:, None])).to(dx.dtype.element_ty), mask=m)
    tl.store(dwp + tl.program_id(0).to(tl.int64) * D + cols, tl.sum(b_dw, 0))


_BR, _NL = 16, 16


class GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, zero_centered):
        shape = x.shape
        D = shape[-1]
        x = x.reshape(-1, D).contiguous()
        gate = gate.reshape(-1, D).contiguous()
        N = x.shape[0]
        y = torch.empty_like(x)
        rstd = torch.empty(N, dtype=torch.float32, device=x.device)
        _gated_rmsnorm_fwd[(triton.cdiv(N, _BR),)](x, gate, weight, y, rstd, N, eps, ZC=zero_centered, D=D, BR=_BR,
                                                    num_warps=4)
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.zc = zero_centered
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x, gate, weight, rstd = ctx.saved_tensors
        N, D = x.shape
        dy = dy.reshape(N, D).contiguous()
        dx = torch.empty_like(x)
        dg = torch.empty_like(gate)
        NP = triton.cdiv(N, _BR * _NL)
        dwp = torch.empty(NP, D, dtype=torch.float32, device=x.device)
        _gated_rmsnorm_bwd[(NP,)](dy, x, gate, weight, rstd, dx, dg, dwp, N, ZC=ctx.zc, D=D, BR=_BR, NL=_NL,
                                  num_warps=4)
        return dx, dg, dwp.sum(0).to(weight.dtype), None, None


def _norm_params(norm):
    """(weight, eps, zero_centered) of a TE / Megatron RMSNorm module, or None if unsupported."""
    w = getattr(norm, "weight", None)
    eps = getattr(norm, "eps", None)
    if eps is None:
        eps = getattr(norm, "epsilon", None)
    zc = getattr(norm, "zero_centered_gamma", None)
    if w is None or eps is None or zc is None or getattr(norm, "bias", None) is not None:
        return None
    if type(norm).__name__ not in ("RMSNorm", "TENorm") and "RMSNorm" not in type(norm).__name__:
        return None
    return w, float(eps), bool(zc)


def apply_musa_gdn_fused_patch():
    global _PATCHED
    if _PATCHED:
        return
    gva = os.environ.get("FLAGSCALE_GDN_GVA", "0") == "1"
    gnorm = os.environ.get("FLAGSCALE_GDN_FUSED_GATED_NORM", "0") == "1"
    if not (gva or gnorm):
        return
    import megatron.core.ssm.gated_delta_net as gdn

    cls = gdn.GatedDeltaNet
    if gva:
        orig_prep = cls._prepare_qkv_for_gated_delta_rule

        def _prepare_qkv_gva(self, qkv, gate, beta, alpha, batch, seq_len):
            if self.gated_delta_rule is not getattr(gdn, "chunk_gated_delta_rule", None):
                return orig_prep(self, qkv, gate, beta, alpha, batch, seq_len)
            query_key, value = torch.split(
                qkv,
                [2 * self.qk_dim_local_tp // self.cp_size, self.v_dim_local_tp // self.cp_size],
                dim=-1,
            )
            query_key = query_key.reshape(batch, seq_len, -1, self.key_head_dim)
            value = value.reshape(batch, seq_len, -1, self.value_head_dim)
            if self.use_qk_l2norm:
                query_key = gdn.l2norm(query_key.contiguous())
            split_size = self.qk_dim_local_tp // self.key_head_dim // self.cp_size
            query, key = torch.split(query_key, [split_size, split_size], dim=2)
            return (query.contiguous(), key.contiguous(), value.contiguous(), gate.contiguous(),
                    beta.contiguous(), alpha.contiguous())

        cls._prepare_qkv_for_gated_delta_rule = _prepare_qkv_gva
    if gnorm:
        orig_gn = cls._apply_gated_norm

        def _apply_gated_norm_fused(self, x, gate):
            p = _norm_params(self.out_norm)
            if p is None or self.activation not in ("silu", "swish") or not x.is_contiguous():
                return orig_gn(self, x, gate)
            w, eps, zc = p
            D = x.shape[-1]
            return GatedRMSNorm.apply(x.reshape(-1, D), gate.reshape(-1, D), w, eps, zc)

        cls._apply_gated_norm = _apply_gated_norm_fused
    _PATCHED = True
    print(f"[FlagScale][MUSA] GDN fusions: gva={gva} fused_gated_norm={gnorm}")
