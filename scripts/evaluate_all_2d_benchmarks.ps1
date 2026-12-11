Write-Host "============================================="
Write-Host "Evaluating Reaction-Diffusion 2D Benchmark"
Write-Host "============================================="
python -m src.evaluate --config configs/reactiondiffusion2d_benchmark.yaml --save-all-metrics --save-traj-rmse
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Reaction Diffusion 2D Evaluation"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "Evaluating Shallow Water 2D Benchmark"
Write-Host "============================================="
python -m src.evaluate --config configs/shallowwater2d_benchmark.yaml --save-all-metrics --save-traj-rmse
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Shallow Water 2D Evaluation"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "All 2D benchmark evaluations completed successfully!"
Write-Host "============================================="
