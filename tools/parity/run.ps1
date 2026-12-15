# Builds the parity harness, runs all scenarios against RocketSim v2.2.1 and writes a report.
# Usage: tools\parity\run.ps1 -Meshes <collision_meshes dir> [-Name run] [-Filter part]   (needs: pandas, numpy)
param([Parameter(Mandatory)] [string]$Meshes, [string]$Name = "parity", [string]$Filter = "", [string]$Python = "python")
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
$vc = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$build = "$here\build"
cmd /c "`"$vc`" >nul 2>nul && cmake -S `"$here`" -B `"$build`" -G Ninja -DCMAKE_BUILD_TYPE=Release >nul 2>nul && cmake --build `"$build`" --target parity 2>&1" | Select-String " error|FAILED" | Select-Object -First 30 | ForEach-Object Line
if ($LASTEXITCODE -ne 0) { throw "build failed" }
New-Item -ItemType Directory -Force "$here\results" | Out-Null
& "$build\parity.exe" $Meshes "$here\results\$Name.csv" $Filter | Select-Object -Last 4
& $Python "$here\analyze.py" "$here\results\$Name.csv" --out "$here\results\$Name.md"

