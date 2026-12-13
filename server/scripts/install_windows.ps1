
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
& $python -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11+ required'"

if (-not (Test-Path ".venv")) { & $python -m venv .venv }
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

$index = if ($env:TORCH_INDEX) { $env:TORCH_INDEX } else { "https://download.pytorch.org/whl/cu132" }
python -m pip install "torch==2.15.0" --index-url $index
python -m pip install -e ".[dev]"

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} else {
    Write-Warning "nvidia-smi not found: generation will fall back to the CPU (very slow)."
}

python -m image_engine doctor

Write-Host ""
Write-Host "Next steps:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python -m image_engine models plan sd15"
Write-Host "  python -m image_engine models download sd15"
Write-Host "  python -m image_engine serve"
Write-Host ""
Write-Host "To reach the server from your phone, allow inbound TCP 8765 on private networks:"
Write-Host '  New-NetFirewallRule -DisplayName "ACIGE" -Direction Inbound -Protocol TCP -LocalPort 8765 -Profile Private -Action Allow'
