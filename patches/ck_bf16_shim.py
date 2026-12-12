"""bf16 兜底补丁。

在 Intel Arc(XPU) + triton-xpu 3.7.2 上，comfy-kitchen triton 后端的
`quantize_int8_rowwise` 直接吃 bf16 输入会编译失败：

    Invalid SPIR-V module: input SPIR-V module uses extension
    'SPV_INTEL_bfloat16_arithmetic' which were disabled by --spirv-ext option

原因是这版 IGC/ocloc 没有为该内核打开 bf16 算术扩展。
把输入临时降到 fp16 走同一颗内核，量化结果按 fp16 精度无损（int8 量化的 scale 本来就只有 ~8 bit 有效位）。

用法：
    import ck_bf16_shim
    ck_bf16_shim.install()
然后把 comfy-kitchen 的 triton 后端打开即可（例如 ComfyUI 加 --enable-triton-backend）。

注意：这是 workaround，不是根治。等上游 triton/IGC 打开 SPV_INTEL_bfloat16_arithmetic 后可以移除。
"""

from __future__ import annotations

import torch


def install(verbose: bool = True) -> None:
    import comfy_kitchen.backends.triton.quantization as q

    orig = getattr(q, "quantize_int8_rowwise", None)
    if orig is None:
        raise RuntimeError("comfy_kitchen 版本不匹配：找不到 quantize_int8_rowwise")
    if getattr(orig, "_ck_xpu_shim", False):
        return

    def quantize_int8_rowwise(x, stochastic_rounding: int = 0):
        if x.dtype == torch.bfloat16:
            qy, qs = orig(x.to(torch.float16), stochastic_rounding)
            return qy, qs
        return orig(x, stochastic_rounding)

    quantize_int8_rowwise._ck_xpu_shim = True
    q.quantize_int8_rowwise = quantize_int8_rowwise

    if verbose:
        print("[ck_bf16_shim] quantize_int8_rowwise: bf16 -> fp16 fallback installed")
