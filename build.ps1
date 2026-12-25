# Builds the simulator library (Windows). Needs Visual Studio 2022 (C++ workload), CUDA Toolkit 12.x, CMake, Ninja.
# Default: only for the GPU in this machine. -Arch all: Turing..Blackwell (about 4 min). -Arch "89;120": specific archs.
param([switch]$Fmad, [string]$Arch = "")
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
if (-not $vs) { $vs = "C:\Program Files\Microsoft Visual Studio\2022\Community" }
$vc = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$flags = "-DCMAKE_BUILD_TYPE=Release"
# Prefer newest CUDA 12.x toolkit if installed (needed for sm_120 Blackwell when an older CUDA is on PATH)
$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if (Test-Path $cudaRoot) {
    $nvcc = Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName "bin\nvcc.exe" } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($nvcc) { $flags += " -DCMAKE_CUDA_COMPILER=`"$($nvcc -replace '\\','/')`"" }
}
if ($Fmad) { $flags += " -DBSIM_FMAD=ON" }
if ($Arch -eq "all") { $Arch = "75;86;89;90;100;120" }
if ($Arch) { $flags += " -DCMAKE_CUDA_ARCHITECTURES=`"$Arch`"" }
cmd /c "`"$vc`" >nul 2>nul && cmake -S `"$here\sim`" -B `"$here\build`" -G Ninja $flags && cmake --build `"$here\build`" 2>&1"
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Host "built: $here\bathysphere\lib"

