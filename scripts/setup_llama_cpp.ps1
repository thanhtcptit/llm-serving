# setup_llama_cpp.ps1 - Download and install llama-server (llama.cpp) on Windows
#
# Usage:
#   .\scripts\setup_llama_cpp.ps1 [options]
#
# Options:
#   -InstallDir     Directory to extract llama-server into  (default: D:\tools\llama-cpp)
#   -Version        Release tag to install, e.g. b5263      (default: latest)
#   -AddToPath      Add InstallDir to user PATH permanently  (default: false)
#   -Force          Re-download even if already installed   (default: false)

param(
    [string] $InstallDir = "D:\tools\llama-cpp",
    [string] $Version    = "latest",
    [switch] $AddToPath,
    [switch] $Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$BinaryName = "llama-server.exe"
$RepoApi    = "https://api.github.com/repos/ggml-org/llama.cpp/releases"

# ---------------------------------------------------------------------------
# Check if already installed
# ---------------------------------------------------------------------------
$targetBin = Join-Path $InstallDir $BinaryName

if ((Test-Path $targetBin) -and -not $Force) {
    Write-Host "llama-server is already installed at: $targetBin" -ForegroundColor Green
    Write-Host "Use -Force to re-download."
    exit 0
}

# ---------------------------------------------------------------------------
# Resolve release version
# ---------------------------------------------------------------------------
Write-Host "Fetching llama.cpp release info..."

$headers = @{ "User-Agent" = "setup_llama_cpp.ps1" }

if ($Version -eq "latest") {
    $release = Invoke-RestMethod -Uri "$RepoApi/latest" -Headers $headers
} else {
    $releases = Invoke-RestMethod -Uri "$RepoApi" -Headers $headers
    $release  = $releases | Where-Object { $_.tag_name -eq $Version } | Select-Object -First 1
    if (-not $release) {
        Write-Host "Error: release '$Version' not found." -ForegroundColor Red
        exit 1
    }
}

$tag = $release.tag_name
Write-Host "  Using release: $tag"

# ---------------------------------------------------------------------------
# Pick the right asset (AVX2 preferred, fall back to no-AVX)
# ---------------------------------------------------------------------------
$asset = $release.assets | Where-Object {
    $_.name -match "llama-.*-bin-win-avx2-x64\.zip"
} | Select-Object -First 1

if (-not $asset) {
    $asset = $release.assets | Where-Object {
        $_.name -match "llama-.*-bin-win-.*x64\.zip"
    } | Select-Object -First 1
}

if (-not $asset) {
    Write-Host "Error: no Windows x64 binary found in release $tag." -ForegroundColor Red
    Write-Host "Available assets:"
    $release.assets | ForEach-Object { Write-Host "  $($_.name)" }
    exit 1
}

Write-Host "  Asset: $($asset.name)"

# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
$tmpDir  = Join-Path $env:TEMP "llama-cpp-setup"
$zipPath = Join-Path $tmpDir $asset.name

New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

Write-Host "Downloading $($asset.name)..."
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath -UseBasicParsing

# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------
Write-Host "Extracting to $InstallDir..."
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$extractTmp = Join-Path $tmpDir "extracted"
if (Test-Path $extractTmp) { Remove-Item $extractTmp -Recurse -Force }
Expand-Archive -Path $zipPath -DestinationPath $extractTmp -Force

# Find llama-server.exe anywhere inside the zip
$foundBin = Get-ChildItem -Path $extractTmp -Recurse -Filter $BinaryName | Select-Object -First 1
if (-not $foundBin) {
    Write-Host "Error: $BinaryName not found inside the archive." -ForegroundColor Red
    exit 1
}

# Copy all DLLs alongside the binary (llama-server needs them at runtime)
$binDir = $foundBin.DirectoryName
Get-ChildItem -Path $binDir -Filter "*.exe" | Copy-Item -Destination $InstallDir -Force
Get-ChildItem -Path $binDir -Filter "*.dll" | Copy-Item -Destination $InstallDir -Force

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------
Remove-Item $tmpDir -Recurse -Force

# ---------------------------------------------------------------------------
# Add to PATH
# ---------------------------------------------------------------------------
if ($AddToPath) {
    $currentPath = [System.Environment]::GetEnvironmentVariable("PATH", "User")
    if ($currentPath -notlike "*$InstallDir*") {
        [System.Environment]::SetEnvironmentVariable("PATH", "$currentPath;$InstallDir", "User")
        Write-Host "Added $InstallDir to user PATH." -ForegroundColor Cyan
        Write-Host "Restart your terminal for PATH changes to take effect."
    } else {
        Write-Host "$InstallDir is already in PATH."
    }
}

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "llama-server installed successfully!" -ForegroundColor Green
Write-Host "  Location : $targetBin"
Write-Host "  Version  : $tag"
Write-Host ""
Write-Host "Start the server with:"
Write-Host "  .\scripts\start_llama_cpp_server.ps1 -Model D:\models\your-model.gguf -ServerBin `"$targetBin`""
