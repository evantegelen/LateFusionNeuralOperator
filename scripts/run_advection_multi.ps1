Get-ChildItem -Path "configs/advection_datasize/*.yaml" | ForEach-Object {
    $cfg = $_.FullName
    Write-Host "Running $cfg"
    python -m src.train --config $cfg
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error running $cfg"
        exit $LASTEXITCODE
    }
}
