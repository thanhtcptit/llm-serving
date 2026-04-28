# start_llama_cpp_server.ps1 - Start llama-server (llama.cpp built-in HTTP server)
#
# Usage:
#   .\scripts\start_llama_cpp_server.ps1 --model D:\models\model.gguf [options]
#
# Options:
#   -Model          Path to GGUF model file           (required)
#   -BindHost       Bind host                         (default: 127.0.0.1)
#   -Port           Bind port                         (default: 8080)
#   -CtxSize        Context window size in tokens     (default: 4096)
#   -NGpuLayers     GPU layers to offload             (default: 0)
#   -Threads        CPU threads (0 = auto)            (default: 0)
#   -Parallel       Parallel request slots            (default: 1)
#   -Alias          Model alias shown in /v1/models   (default: filename)
#   -ServerBin      Path to llama-server binary       (default: auto-detect)

param(
    [string]  $Model       = "",
    [string]  $BindHost    = "127.0.0.1",
    [int]     $Port        = 8080,
    [int]     $CtxSize     = 4096,
    [int]     $NGpuLayers  = 0,
    [int]     $Threads     = 0,
    [int]     $Parallel    = 1,
    [string]  $Alias       = "",
    [string]  $ServerBin   = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
if (-not $Model) {
    Write-Host "Error: -Model is required." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $Model -PathType Leaf)) {
    Write-Host "Error: model file not found: $Model" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------------------
# Locate llama-server binary
# ---------------------------------------------------------------------------
if (-not $ServerBin) {
    $candidates = @(
        "llama-server.exe",
        ".\llama-server.exe",
        ".\build\bin\llama-server.exe",
        ".\llama.cpp\build\bin\llama-server.exe"
    )

    foreach ($candidate in $candidates) {
        $resolved = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($resolved) {
            $ServerBin = $resolved.Source
            break
        }
        if (Test-Path $candidate -PathType Leaf) {
            $ServerBin = (Resolve-Path $candidate).Path
            break
        }
    }
}

if (-not $ServerBin) {
    Write-Host "Error: llama-server binary not found." -ForegroundColor Red
    Write-Host "  Download a release from https://github.com/ggml-org/llama.cpp/releases"
    Write-Host "  or build from source, then pass -ServerBin C:\path\to\llama-server.exe"
    exit 1
}

# ---------------------------------------------------------------------------
# Derive alias from filename if not provided
# ---------------------------------------------------------------------------
if (-not $Alias) {
    $Alias = [System.IO.Path]::GetFileNameWithoutExtension($Model)
}

# ---------------------------------------------------------------------------
# Build argument list
# ---------------------------------------------------------------------------
$cmdArgs = @(
    "--model",        $Model,
    "--host",         $BindHost,
    "--port",         $Port,
    "--ctx-size",     $CtxSize,
    "--n-gpu-layers", $NGpuLayers,
    "--parallel",     $Parallel,
    "--alias",        $Alias
)

if ($Threads -gt 0) {
    $cmdArgs += "--threads", $Threads
}

# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------
Write-Host "Starting llama-server..."
Write-Host "  Binary     : $ServerBin"
Write-Host "  Model      : $Model"
Write-Host "  Alias      : $Alias"
Write-Host "  Address    : http://${BindHost}:${Port}"
Write-Host "  Context    : $CtxSize tokens"
Write-Host "  GPU layers : $NGpuLayers"
Write-Host "  Parallel   : $Parallel slot(s)"
Write-Host ""
Write-Host "OpenAI-compatible endpoints:"
Write-Host "  http://${BindHost}:${Port}/v1/models"
Write-Host "  http://${BindHost}:${Port}/v1/chat/completions"
Write-Host "  http://${BindHost}:${Port}/v1/completions"
Write-Host ""

& $ServerBin @cmdArgs
