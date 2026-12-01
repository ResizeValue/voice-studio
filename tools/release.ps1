# Build a release: dist/VoiceStudio (PyInstaller), release/VoiceStudio-<v>-Setup.exe (Inno Setup),
# release/VoiceStudio-<v>-portable.zip. Run from the repo root:  powershell -File tools\release.ps1
# Needs: runtimes\app (python with pywebview, numpy, scipy, soundfile, pyinstaller, pillow), Inno Setup 6.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$py = Join-Path $root 'runtimes\app\Scripts\python.exe'
$version = (& $py -c "import sys; sys.path.insert(0, '.'); from studio.settings import VERSION; print(VERSION)").Trim()
Write-Host "Voice Studio $version"

& $py tools\make_icon.py
& $py -m PyInstaller build\VoiceStudio.spec --noconfirm --distpath dist --workpath build\work
if ($LASTEXITCODE) { throw 'PyInstaller failed' }

# the frozen app must start, find its resources, answer without a window and reach GitHub over HTTPS
# (--check-update: a build on a non-standard base Python once shipped with a broken ssl module)
$test = Start-Process -FilePath dist\VoiceStudio\VoiceStudio.exe -ArgumentList '--selftest','--check-update' -PassThru -Wait
Get-Content "$env:LOCALAPPDATA\VoiceStudio\logs\selftest.json" -Raw | Write-Host
if ($test.ExitCode) { throw "self-test failed (exit $($test.ExitCode))" }

New-Item -ItemType Directory -Force release | Out-Null
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw 'Inno Setup 6 not found (winget install JRSoftware.InnoSetup)' }
& $iscc /Q "/DVersion=$version" build\installer.iss
if ($LASTEXITCODE) { throw 'Inno Setup failed' }

$zip = "release\VoiceStudio-$version-portable.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path dist\VoiceStudio -DestinationPath $zip -CompressionLevel Optimal
foreach ($file in Get-ChildItem release -Filter "*$version*") {
    $hash = (Get-FileHash -Path $file.FullName -Algorithm SHA256).Hash.ToLower()
    Write-Host ('{0}  {1:N1} MB  sha256 {2}' -f $file.Name, ($file.Length / 1MB), $hash)
}
