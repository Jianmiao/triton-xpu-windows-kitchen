# 自动匹配 torch 所需的 triton-xpu 版本，并安装到指定 venv
# 用法： .\install_triton_xpu.ps1 -Python "E:\MiniMaxMusic\venv\Scripts\python.exe"
param(
    [Parameter(Mandatory = $true)][string]$Python,
    [string]$DownloadDir = "$env:TEMP\triton_xpu"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $DownloadDir | Out-Null

# 1) 读出 torch 要求的 triton-xpu 版本
$req = & $Python -c "import importlib.metadata as m; print(';'.join(r for r in (m.requires('torch') or []) if r.startswith('triton')))"
if (-not $req) { throw "torch 元数据里没有 triton 依赖，确认这是 XPU 版 torch" }
$ver = ($req -split '==')[1].Trim()
$pyTag = (& $Python -c "import sys; print('cp%d%d' % sys.version_info[:2])").Trim()
Write-Host "torch 要求 triton-xpu $ver , 当前解释器 $pyTag"

# 2) 在 PyTorch XPU 索引里找对应轮子
$indexUrl = "https://download.pytorch.org/whl/xpu/triton-xpu/"
$links = (Invoke-WebRequest $indexUrl -TimeoutSec 60).Links.href
$match = $links | Where-Object { $_ -match "triton_xpu-$([regex]::Escape($ver))-.*$pyTag.*win_amd64\.whl" } | Select-Object -Last 1
if (-not $match) { throw "索引里没有 $ver 的 $pyTag win 轮子，去 $indexUrl 手动确认" }
$url = ($match -split '#')[0]
$whl = Join-Path $DownloadDir (Split-Path $url -Leaf)
Write-Host "下载 $url"
Invoke-WebRequest $url -OutFile $whl -TimeoutSec 600

# 3) 安装（--no-deps，避免动到 torch 自己的依赖树）
uv pip install --python $Python --no-deps $whl
uv pip install --python $Python pyelftools
Write-Host "完成。跑 verify/verify_xpu.py 验证。"
