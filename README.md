# triton-xpu-windows-kitchen

在 **Windows + Intel Arc(XPU)** 上把 **Triton** 跑起来，并点亮 **ComfyUI / comfy-kitchen 的 triton 后端**的完整踩坑记录、安装脚本与基准数据。

> 目标场景：本地跑 MiniMax Music 3（int8 权重的 DiT + 自回归解码）这类 ComfyUI 音频/视频工作流，原先因为 `No module named 'triton'` 全量回退到 eager。

## 结论先说

| 项目 | 结果 |
|---|---|
| Triton XPU 在 Windows 能否用 | **能**，需要 `triton_xpu`（PyTorch 官方 XPU 轮子），不是 PyPI 的 `triton` / `triton-xpu` |
| 版本必须对齐 | `torch 2.13.0+xpu` 要求 **`triton-xpu==3.7.2`**，装 3.5.0 会卡在 `sycl8.dll` 找不到 |
| 额外依赖 | `intel-sycl-rt`（torch 自带 2026.0.0，提供 sycl9）+ `pyelftools` |
| ComfyUI 开关 | 必须显式加 `--enable-triton-backend`，否则 triton 后端被 `registry.disable("triton")` |
| int8 单行解码 (M=1) | **9.66×** 加速（8.96 ms → 0.93 ms） |
| int8 大 batch (M=256) | 0.91×（略慢，Arc iGPU 无 DPAS，`tl.dot` 走 FMA） |
| 真实模型 AR 采样 | 11.0 s/it → **8.75 s/it**（约 1.26×，751 步的 30 秒片段） |
| 已知坑 | bf16 输入的 `quantize_int8_rowwise` 触发 `SPV_INTEL_bfloat16_arithmetic` 未启用 → SPIR-V 校验失败 |

## 1. 安装

```powershell
# 1) 查当前 torch 需要的 triton 版本（别凭感觉装）
python -c "import importlib.metadata as m; print([r for r in m.requires('torch') if 'triton' in r])"
# 例：triton-xpu==3.7.2

# 2) 从 PyTorch 的 XPU 索引下载对应 cp 版本的 win 轮子
#    https://download.pytorch.org/whl/xpu/triton-xpu/
#    文件名形如 triton_xpu-3.7.2-cp310-cp310-win_amd64.whl

uv pip install --python <venv>\Scripts\python.exe --no-deps triton_xpu-3.7.2-cp310-cp310-win_amd64.whl
uv pip install --python <venv>\Scripts\python.exe pyelftools
```

也可以直接跑仓库里的 `install/install_triton_xpu.ps1`，它会自动读 torch 的依赖版本再挑轮子。

## 2. 验证

```powershell
python verify/verify_xpu.py
```

正常输出应包含：

```
triton 3.7.2
target GPUTarget(backend='xpu', arch={'name': 'Intel(R) Arc(TM) Graphics', 'arch': 'mtl', ...}, warp_size=32)
add ok: True
```

如果报 `sycl headers not found`：清掉旧版 `pytorch-triton-xpu`，换成与 torch 同版本的 `triton-xpu`；
如果报 `No module named 'elftools'`：装 `pyelftools`。

## 3. 点亮 comfy-kitchen triton 后端

```powershell
python ComfyUI\main.py --base-directory <base> --port 8189 --enable-triton-backend
```

启动日志里应该出现：

```
[INFO] Found triton 3.7.2. Enabling comfy-kitchen triton backend.
[INFO] Found comfy_kitchen backend triton: {'available': True, 'disabled': False, ...}
```

不加这个开关时日志是 `'available': True, 'disabled': True`，属于正常现象（ComfyUI 默认关掉 triton）。

## 4. 基准数据

测试机：RedmiBook Pro 14，Intel Arc iGPU（Meteor Lake，`arch='mtl'`，112 EU，共享 27 GB），
torch 2.13.0+xpu / triton 3.7.2 / Windows 11。

`bench/bench_ck.py` 输出（每个用例 20 次迭代取均值）：

| 用例 | eager | triton | 倍数 |
|---|---|---|---|
| `int8_linear` M=256 K=2048 N=2048 | 14.96 ms | 16.50 ms | 0.91× |
| `int8_linear` convrot M=256 | 13.90 ms | 16.11 ms | 0.86× |
| `int8_linear` **M=1** K=2048 N=2048 | 8.96 ms | **0.93 ms** | **9.66×** |
| `rms_adaln` 256×2048 | 0.169 ms | 0.368 ms | 0.46× |

端到端：MiniMax Music 3，30 秒片段，AR 采样 751 步

- 纯 eager：11.0 s/it，约 2 小时 18 分
- 开 triton：8.75 s/it，约 1 小时 49 分

结论：**M=1 的 int8 线代是 triton 的主场**（自回归逐 token 解码），大 batch 上 Arc iGPU 没有 DPAS，
`tl.dot` 退回 FMA，反而打不过 oneDNN 的 eager 路径。

## 5. 已知问题

1. `quantize_int8_rowwise(bf16)` 编译失败：
   `Invalid SPIR-V module: uses extension 'SPV_INTEL_bfloat16_arithmetic' which were disabled by --spirv-ext`
   → 见 `patches/ck_bf16_shim.py`，把 bf16 临时降到 fp16 调用，量化后再转回。
2. `pytorch-triton-xpu` 与 `triton-xpu` 是两个包，前者对不上 torch 2.13 的 ABI（要 sycl8，实际环境是 sycl9）。
3. 首次编译内核有几十秒 warmup，基准里已做 3 次预热。

## 6. 文件

```
install/install_triton_xpu.ps1   自动选版本并安装
verify/verify_xpu.py             驱动/内核冒烟测试
bench/bench_ck.py                eager vs triton 对比
bench/bench_results.json         本机原始数据
patches/ck_bf16_shim.py          bf16 → fp16 兜底补丁
```

## License

MIT
