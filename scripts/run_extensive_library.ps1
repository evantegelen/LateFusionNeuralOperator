param (
    [string]$Equation = "all",
    [switch]$Include2D = $false
)

$ErrorActionPreference = "Stop"

# Ensure we are in project root
$ProjectRoot = Resolve-Path "$PSScriptRoot\.."
if (-not (Test-Path "$ProjectRoot\src")) {
    $ProjectRoot = Get-Location
}
Set-Location $ProjectRoot

Write-Host "=========================================================="
Write-Host "   Late Fusion FNO Extensive Library Training Suite       "
Write-Host "=========================================================="
Write-Host "Project Root: $ProjectRoot"
Write-Host "Candidate terms: 28 (Base, Quad, Cross, Trig, Exp, Mod)"
Write-Host "Seeds: [123, 234, 345, 456, 567] (5 seeds)"
Write-Host "Sparsity Weights: [1e-3, 1e-5, 1e-7] (3 levels)"
Write-Host "Models per equation: 15"
Write-Host "=========================================================="

function Run-EquationBenchmark {
    param (
        [string]$Name,
        [string]$ConfigFile
    )

    Write-Host "`n----------------------------------------------------------"
    Write-Host "Starting: $Name"
    Write-Host "Config:   $ConfigFile"
    Write-Host "----------------------------------------------------------"

    python -m src.train --config $ConfigFile
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Error occurred while training $Name (Exit Code: $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
    Write-Host "Completed: $Name successfully!`n"
}

# 1. 1D Advection
if ($Equation -eq "all" -or $Equation -eq "advection") {
    Run-EquationBenchmark -Name "1D Advection" -ConfigFile "configs/extensive_library/advection_benchmark.yaml"
}

# 2. 1D Burgers
if ($Equation -eq "all" -or $Equation -eq "burgers") {
    Run-EquationBenchmark -Name "1D Burgers" -ConfigFile "configs/extensive_library/burgers_benchmark.yaml"
}

# 3. 1D Reaction-Diffusion
if ($Equation -eq "all" -or $Equation -eq "reactiondiffusion" -or $Equation -eq "reactiondiffusion1d") {
    Run-EquationBenchmark -Name "1D Reaction-Diffusion" -ConfigFile "configs/extensive_library/reactiondiffusion1d_benchmark.yaml"
}

# 4. 1D Shallow-Water
if ($Equation -eq "all" -or $Equation -eq "shallowwater" -or $Equation -eq "shallowwater1d") {
    Run-EquationBenchmark -Name "1D Shallow-Water" -ConfigFile "configs/extensive_library/shallowwater_benchmark.yaml"
}

# Optional 2D benchmarks
if ($Include2D -or $Equation -eq "reactiondiffusion2d") {
    Run-EquationBenchmark -Name "2D Reaction-Diffusion" -ConfigFile "configs/extensive_library/reactiondiffusion2d_benchmark.yaml"
}

if ($Include2D -or $Equation -eq "shallowwater2d") {
    Run-EquationBenchmark -Name "2D Shallow-Water" -ConfigFile "configs/extensive_library/shallowwater2d_benchmark.yaml"
}

Write-Host "=========================================================="
Write-Host "All specified extensive library trainings completed!"
Write-Host "=========================================================="
