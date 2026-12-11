Write-Host "============================================="
Write-Host "Running Reaction-Diffusion 2D Benchmark"
Write-Host "============================================="
python -m src.train --config configs/reactiondiffusion2d_benchmark.yaml
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Reaction Diffusion 2D"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "Running Shallow Water 2D Benchmark"
Write-Host "============================================="
python -m src.train --config configs/shallowwater2d_benchmark.yaml
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Shallow Water 2D"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "All 2D benchmarks completed successfully!"
Write-Host "============================================="
