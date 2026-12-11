# Late Fusion Neural Operators

This repository contains the code accompanying the paper:

**Late Fusion Neural Operators for Generalization Across Parameter Space in Partial Differential Equations**.

---

## Project Structure

* **`src/`**: Core implementation containing training, evaluation, model architectures, and utilities.
* **`configs/`**: Benchmark, ablation, and sweep configuration files.
* **`data/`**: PDE simulation data (1D benchmark datasets included).
* **`notebooks/`**: Jupyter notebooks that reproduce all tables and figures from the paper.
* **`scripts/`**: Scripts for running benchmarks, ablations, and evaluations.
* **`final_outputs/Figures/`**: Rendered PDF figures from the paper.

---

## Data Structure and Availability

### Data Availability
All dataset files can be generated using PDEBench with some small modifications. Due to size restrictions, **only data for the 1D benchmarks has been included** in this repository.

### Data Directory and Files
The data directory should contain subfolders for each equation (e.g., `data/Advection/`, `data/Burgers/`). Each subfolder must contain the following three files:
* `data_train.pt`: Training set.
* `data_test_id.pt`: In-domain test set.
* `data_test_od.pt`: Out-domain test set.

### Tensor Shapes
Each `.pt` file contains a dictionary of the following tensors:

#### **1D Datasets**
* **`states`**: `[B, T, X, V]` 
* **`parameter`**: `[B,P]` (2D Tensor)
* **`t`**: `[T]` (1D Tensor)
* **`x`**: `[X]` (1D Tensor)

where B is the number of trajectories, T the number of timesteps, X the number of spatial points, V the number of variables and P the number of parameters.

#### **2D Datasets**
* **`states`**: `[B, T, X, Y, V]` 
* **`parameter`**: `[B, P]`
* **`t`**: `[T]` 
* **`x`**: `[X]` 
* **`y`**: `[Y]`

where Y is the number of spatial points in the Y direction.

---

## Running and Evaluating Benchmarks

We use config files to define our benchmarks. Below is how to run the training and evaluation.

### 1. Training the Benchmarks

#### **1D Case Benchmarks**
To train all 1D benchmarks (advection, Burgers, shallow-water, and reaction-diffusion 1D):
```powershell
.\scripts\run_all_benchmarks.ps1
```
Or train a specific benchmark config:
```bash
python -m src.train --config configs/advection_benchmark.yaml
```

#### **2D Case Benchmarks**
To train all 2D benchmarks (shallow-water 2D and reaction-diffusion 2D):
```powershell
.\scripts\run_all_2d_benchmarks.ps1
```
Or train a specific 2D benchmark config:
```bash
python -m src.train --config configs/reactiondiffusion2d_benchmark.yaml
```

### 2. Evaluating the Benchmarks
The evaluation entrypoint is `src/evaluate.py`. It collects validation metrics, identifies the best sweep combinations, and performs test evaluations across in-domain and out-domain scenarios.

#### **PowerShell Scripts**
To evaluate all trained 1D or 2D benchmarks:
```powershell
# Evaluate all 1D benchmarks
.\scripts\evaluate_all_benchmarks.ps1

# Evaluate all 2D benchmarks
.\scripts\evaluate_all_2d_benchmarks.ps1
```

#### **Direct Command**
To manually evaluate a specific benchmark config:
```bash
python -m src.evaluate --config configs/advection_benchmark.yaml --checkpoint best
```

#### **Useful Optional Flags**
* `--domains id od`: Domains to evaluate.
* `--save-all-metrics`: Computes and saves all metrics.
* `--save-traj-rmse`: Computes and saves trajectory-level RMSE.
* `--output-dir <dir>`: Root output directory (defaults to `outputs`; pass `final_outputs` if evaluating `final_outputs/`).

*Evaluation outputs are written to `<output_dir>/<experiment_name>/evaluation/`.*

---

## Running and Evaluating Ablations

We perform multiple ablations to test model robustness and behavior under different conditions.

### 1. Sparsity & Library Ablation
Evaluates the relationship between choice of library and the sparsity coefficient on 1D Advection:
```bash
# 1. Run training
python -m src.train --config configs/advection_library.yaml

# 2. Evaluate and plot using notebooks/advection_library.ipynb
```

### 2. Extensive & Misspecified Libraries
Evaluates a single generic extensive library across all 1D benchmarks (`configs/extensive_library/*.yaml`) and misspecified libraries on 1D Advection (`configs/misspecified_library/advection_benchmark.yaml`):
```powershell
# 1. Run training
.\scripts\run_extensive_library.ps1
python -m src.train --config configs/misspecified_library/advection_benchmark.yaml

# 2. Evaluate and generate tables using notebooks/library_generalization_1d.ipynb
```

### 3. Alternative Fusion Methods
Compares library-based fusion against Bilinear, MLP, and Cross-attention (`configs/advection_alternatives.yaml` and `configs/reactiondiffusion1d_alternatives.yaml`), summarized via `notebooks/fusion_comparison_1d.ipynb`.

### 4. Noise Ablation
Tests robustness when noise is added to the states or parameters (`configs/advection_noisy/*.yaml`):
```powershell
# 1. Run training for all noise configs in configs/advection_noisy/
.\scripts\run_advection_noisy.ps1

# 2. Evaluate and generate figures using notebooks/advection_noisy.ipynb (or scripts/evaluate_advection_noisy.py)
```

### 5. Data Size Ablation
Evaluates performance across varying training set sizes (`configs/advection_datasize/*.yaml`):
```powershell
# 1. Run training for all data size configs in configs/advection_datasize/
.\scripts\run_advection_multi.ps1

# 2. Evaluate and generate figures using notebooks/advection_multi.ipynb (or .\scripts\evaluate_advection_multi.ps1)
```

---

## Generating Figures and Tables

All paper figures and tables are generated from evaluation outputs using the Jupyter notebooks in `notebooks/`:

| Notebook | Output |
| :--- | :--- |
| `notebooks/metric_tables_1d.ipynb` | 1D RMSE & all-metrics LaTeX tables |
| `notebooks/metric_tables_2d.ipynb` | 2D RMSE & all-metrics LaTeX tables |
| `notebooks/heatmap_figure_1d.ipynb` | 1D ID/OD prediction & error heatmaps (non-residual & residual) |
| `notebooks/heatmap_figure_2d.ipynb` | 2D ID/OD prediction & error heatmaps (non-residual & residual) |
| `notebooks/parametererror_figures.ipynb` | 1D RMSE across parameter space (non-residual & residual) |
| `notebooks/rmse_over_time_2d.ipynb` | 2D Shallow-Water RMSE over rollout time |
| `notebooks/advection_library.ipynb` | Library complexity vs. sparsity ablation plot |
| `notebooks/advection_noisy.ipynb` | Parameter/state noise robustness plot |
| `notebooks/advection_multi.ipynb` | Training sample size & sampling strategy plot |
| `notebooks/fusion_comparison_1d.ipynb` | Library vs. Bilinear, MLP, and Cross-attention table |
| `notebooks/library_generalization_1d.ipynb` | Extensive generic & misspecified library tables |
| `notebooks/visualise_data.ipynb` | Dataset inspection & visualization |

---

## Running CAPE-FNO Benchmarks (Optional)

If you also want to run CAPE-FNO benchmarks:

1. Install CAPE locally: https://github.com/nec-research/CAPE-ML4Sci
2. In CAPE `models/PrmEmb/PrmEmb.py` (or `models/PrmEmbd/PrmEmbd.py`, depending on CAPE version), edit the block around lines 338-340:
   * Remove `sigmoid` and `log`
   * Use `x_p` as direct input to `gelu` (avoids issues with negative values)
3. Add the path to your local CAPE installation to your `.env` file:
   ```env
   CAPE_ML4SCI_PATH=/path/to/CAPE-ML4Sci
   ```
4. Uncomment or ensure that this path is correctly inserted into the Python path inside `src/models/cape_fno.py`.
