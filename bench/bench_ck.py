"""comfy_kitchen eager vs triton 后端对比（Intel Arc XPU / Windows）"""
import time, json
import torch
import comfy_kitchen as ck
from comfy_kitchen.registry import registry

DEV = "xpu"
torch.manual_seed(0)


def sync():
    torch.xpu.synchronize()


def bench(fn, iters=20, warmup=3):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) / iters * 1000.0  # ms


def run_case(name, make_inputs, call, iters=20):
    out = {}
    inp = make_inputs()
    for backend in ("eager", "triton"):
        try:
            with registry.use_backend(backend):
                fn = lambda: call(*inp)
                ms = bench(fn, iters=iters)
                ref = fn()
                out[backend] = {"ms": round(ms, 3), "sample": ref.float().flatten()[:4].tolist()}
        except Exception as e:
            out[backend] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
    if "ms" in out.get("eager", {}) and "ms" in out.get("triton", {}):
        out["speedup"] = round(out["eager"]["ms"] / out["triton"]["ms"], 2)
        d = (torch.tensor(out["eager"]["sample"]) - torch.tensor(out["triton"]["sample"])).abs().max().item()
        out["sample_diff"] = round(d, 5)
    print(f"{name:38s} " + json.dumps({k: (v if k != 'sample' else None) for k, v in out.items() if k != 'sample'}, ensure_ascii=False))
    return out


def make_int8_linear(m, k, n, convrot=False):
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randint(-127, 127, (n, k), device=DEV, dtype=torch.int8)
    ws = torch.rand(n, device=DEV, dtype=torch.float32) / 1000.0
    return (x, w, ws, None, torch.bfloat16, convrot, 256)


def main():
    print("torch", torch.__version__, "| xpu", torch.xpu.get_device_name(0))
    results = {}
    results["int8_linear_256x2048x2048"] = run_case(
        "int8_linear M256 K2048 N2048",
        lambda: make_int8_linear(256, 2048, 2048),
        lambda x, w, ws, b, dt, cr, gs: ck.int8_linear(x, w, ws, b, dt, cr, gs))
    results["int8_linear_convrot"] = run_case(
        "int8_linear convrot M256 K2048 N2048",
        lambda: make_int8_linear(256, 2048, 2048, True),
        lambda x, w, ws, b, dt, cr, gs: ck.int8_linear(x, w, ws, b, dt, cr, gs))
    results["int8_linear_m1"] = run_case(
        "int8_linear M1 K2048 N2048",
        lambda: make_int8_linear(1, 2048, 2048),
        lambda x, w, ws, b, dt, cr, gs: ck.int8_linear(x, w, ws, b, dt, cr, gs))
    results["quantize_rowwise"] = run_case(
        "quantize_int8_rowwise 256x2048",
        lambda: (torch.randn(256, 2048, device=DEV, dtype=torch.bfloat16),),
        lambda x: ck.quantize_int8_rowwise(x))
    results["rms_adaln"] = run_case(
        "rms_adaln 256x2048",
        lambda: (torch.randn(256, 2048, device=DEV, dtype=torch.bfloat16),
                 torch.randn(2048, device=DEV, dtype=torch.bfloat16),
                 torch.randn(2048, device=DEV, dtype=torch.bfloat16)),
        lambda x, s, sh: ck.rms_adaln(x, s, sh))
    json.dump(results, open("bench_results.json", "w"), indent=1, ensure_ascii=False)
    print("saved bench_results.json")


if __name__ == "__main__":
    main()
