$ErrorActionPreference = "Stop"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

# Ensure python uses active environment or conda leda
$pyExe = "python"
try {
    & python -c "import torch" 2>$null
    if ($LASTEXITCODE -ne 0) {
        $pyExe = "conda run --no-capture-output -n leda python"
    }
} catch {
    $pyExe = "conda run --no-capture-output -n leda python"
}

foreach ($cfg in Get-ChildItem -Path "configs\advection_noisy" -Filter "*.yaml") {
    Write-Host "=========================================" -ForegroundColor Cyan
    Write-Host "Running $($cfg.FullName)" -ForegroundColor Cyan
    Write-Host "=========================================" -ForegroundColor Cyan
    if ($pyExe -like "conda*") {
        conda run --no-capture-output -n leda python -m src.train --config $cfg.FullName
    } else {
        python -m src.train --config $cfg.FullName
    }
}
