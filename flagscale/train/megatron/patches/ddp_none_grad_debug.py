"""Debug patch (FLAGSCALE_DDP_NONE_GRAD_DEBUG=1): find params whose DDP backward
hook fires with param.grad None, which trips the overlap_grad_reduce assertion.

Re-implements DistributedDataParallel._make_backward_post_hook without the
assertion and logs (once per name, rank 0 of each node) the parameter name and
whether its grad was already fused into main_grad.
"""

import os

import torch

_PATCHED = False


def apply_ddp_none_grad_debug_patch():
    global _PATCHED
    if _PATCHED:
        return
    from megatron.core.distributed import distributed_data_parallel as ddp_mod

    DDP = ddp_mod.DistributedDataParallel
    seen = set()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    def _make_backward_post_hook(self, param: torch.nn.Parameter):
        def hook(*unused):
            if ddp_mod.is_graph_capturing():
                return
            if param in self.param_to_bucket_group:
                assert param.requires_grad
                if param.grad is None and self.ddp_config.overlap_grad_reduce:
                    names = getattr(self, "_dbg_param_names", None)
                    if names is None:
                        names = {p: n for n, p in self.module.named_parameters()}
                        self._dbg_param_names = names
                    name = names.get(param, "?")
                    if name not in seen and local_rank == 0:
                        seen.add(name)
                        print(
                            f"[ddp-none-grad] rank {torch.distributed.get_rank()} {name} "
                            f"shape={tuple(param.shape)} "
                            f"grad_added_to_main_grad={getattr(param, 'grad_added_to_main_grad', None)}",
                            flush=True,
                        )
                if param.grad is not None and (
                    not param.grad_added_to_main_grad or getattr(param, "zero_out_wgrad", False)
                ):
                    param.main_grad.add_(param.grad.data)
                param.grad = None
                if self.ddp_config.overlap_grad_reduce:
                    self.param_to_bucket_group[param].register_grad_ready(
                        param, self.force_all_reduce
                    )

        return hook

    DDP._make_backward_post_hook = _make_backward_post_hook
    _PATCHED = True
