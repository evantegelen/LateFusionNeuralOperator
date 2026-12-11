Write-Host "============================================="
Write-Host "Running Advection Benchmark"
Write-Host "============================================="
python -m src.train --config configs/advection_benchmark.yaml
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Advection"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "Running Burgers Benchmark"
Write-Host "============================================="
python -m src.train --config configs/burgers_benchmark.yaml
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Burgers"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "Running Shallow Water Benchmark"
Write-Host "============================================="
python -m src.train --config configs/shallowwater_benchmark.yaml
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Shallow Water"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "Running Reaction-Diffusion 1D Benchmark"
Write-Host "============================================="
python -m src.train --config configs/reactiondiffusion1d_benchmark.yaml
if ($LASTEXITCODE -ne 0) { Write-Host "Error in Reaction Diffusion"; exit $LASTEXITCODE }

Write-Host "============================================="
Write-Host "All benchmarks completed successfully!"
Write-Host "============================================="
