Write-Host "============================================="
Write-Host "Evaluating Advection Benchmark"
Write-Host "============================================="
python -m src.evaluate --config configs/advection_benchmark.yaml --save-all-metrics --save-traj-rmse
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Advection Evaluation"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "Evaluating Burgers Benchmark"
Write-Host "============================================="
python -m src.evaluate --config configs/burgers_benchmark.yaml --save-all-metrics --save-traj-rmse
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Burgers Evaluation"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "Evaluating Shallow Water Benchmark"
Write-Host "============================================="
python -m src.evaluate --config configs/shallowwater_benchmark.yaml --save-all-metrics --save-traj-rmse
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Shallow Water Evaluation"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "Evaluating Reaction-Diffusion 1D Benchmark"
Write-Host "============================================="
python -m src.evaluate --config configs/reactiondiffusion1d_benchmark.yaml --save-all-metrics --save-traj-rmse
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Reaction Diffusion Evaluation"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "All benchmark evaluations completed successfully!"
Write-Host "============================================="
