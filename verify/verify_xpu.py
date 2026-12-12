import time
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(X, Y, O, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(X + off, mask=mask, other=0.0)
    y = tl.load(Y + off, mask=mask, other=0.0)
    tl.store(O + off, x + y, mask=mask)


@triton.jit
def i8_dequant_linear(X, W, S, O, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """fused int8 matmul + per-channel dequant, fp32 accumulate"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(X + rm[:, None] * K + (k0 + rk)[None, :], mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K), other=0)
        b = tl.load(W + rn[None, :] * K + (k0 + rk)[:, None], mask=(rn[None, :] < N) & ((k0 + rk)[:, None] < K), other=0)
        acc += tl.dot(a.to(tl.float16), b.to(tl.float16))
    s = tl.load(S + rn, mask=rn < N, other=1.0)
    tl.store(O + rm[:, None] * N + rn[None, :], acc * s[None, :], mask=(rm[:, None] < M) & (rn[None, :] < N))


def main():
    n = 1 << 20
    x = torch.randn(n, device="xpu", dtype=torch.float32)
    y = torch.randn(n, device="xpu", dtype=torch.float32)
    o = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    add_kernel[grid](x, y, o, n, BLOCK=1024)
    torch.xpu.synchronize()
    print("add ok:", torch.allclose(o, x + y, atol=1e-5))

    t0 = time.time()
    for _ in range(50):
        add_kernel[grid](x, y, o, n, BLOCK=1024)
    torch.xpu.synchronize()
    print("add 50 iter: %.3fs" % (time.time() - t0))

    M = N = K = 1024
    xa = torch.randint(-127, 127, (M, K), device="xpu", dtype=torch.int8)
    w = torch.randint(-127, 127, (N, K), device="xpu", dtype=torch.int8)
    s = torch.rand(N, device="xpu", dtype=torch.float32)
    out = torch.empty(M, N, device="xpu", dtype=torch.float32)
    g2 = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    i8_dequant_linear[g2](xa, w, s, out, M, N, K, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32)
    torch.xpu.synchronize()
    ref = (xa.to(torch.float32) @ w.to(torch.float32).T) * s
    print("i8 matmul maxerr:", (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-6))

    t0 = time.time()
    for _ in range(20):
        i8_dequant_linear[g2](xa, w, s, out, M, N, K, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32)
    torch.xpu.synchronize()
    print("i8 matmul 20 iter: %.3fs" % (time.time() - t0))

    t0 = time.time()
    for _ in range(20):
        r = (xa.to(torch.float32) @ w.to(torch.float32).T) * s
    torch.xpu.synchronize()
    print("eager fp32 20 iter: %.3fs" % (time.time() - t0))


if __name__ == "__main__":
    print("torch", torch.__version__)
    from triton.runtime import driver
    print("triton", triton.__version__)
    print("target", driver.active.get_current_target())
    main()
