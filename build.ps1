# Builds the simulator library (Windows). Needs Visual Studio 2022 (C++ workload), CUDA Toolkit 12.x, CMake, Ninja.
# Default: only for the GPU in this machine. -Arch all: Turing..Blackwell (~15 min). -Arch 89: one architecture.
param([switch]$Fmad, [string]$Arch = "")
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
$vc = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$flags = "-DCMAKE_BUILD_TYPE=Release"
if ($Fmad) { $flags += " -DBSIM_FMAD=ON" }
if ($Arch -eq "all") { $Arch = "75;86;89;90;100;120" }
if ($Arch) { $flags += " -DCMAKE_CUDA_ARCHITECTURES=`"$Arch`"" }
cmd /c "`"$vc`" >nul 2>nul && cmake -S `"$here\sim`" -B `"$here\build`" -G Ninja $flags && cmake --build `"$here\build`" 2>&1"
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Host "built: $here\bathysphere\lib"

