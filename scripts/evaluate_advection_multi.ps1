Get-ChildItem -Path "configs/advection_datasize/*.yaml" | ForEach-Object {
    $cfg = $_.FullName
    Write-Host "Evaluating $cfg"
    python -m src.evaluate --config $cfg --checkpoint best --domains id od --batch-size-test 500 --save-all-metrics --save-traj-rmse
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error evaluating $cfg"
        exit $LASTEXITCODE
    }
}
