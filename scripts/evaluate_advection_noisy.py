import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.configs.training_config import load_config, build_run_plan
from src.utils.evaluation.evaluation import evaluate_run_test

def main():
    config_dir = Path("configs/advection_noisy")
    configs = list(config_dir.glob("*.yaml"))
    
    rows = []
    failures = []
    
    for config_path in configs:
        print(f"Loading config: {config_path}")
        cfg = load_config(str(config_path))
        run_cfgs = build_run_plan(cfg)
        
        # Parse noise type and level from the experiment name, e.g. advection_noisy_both_low
        exp_name = cfg.get("experiment_name", config_path.stem)
        parts = exp_name.split("_")
        if len(parts) >= 4:
            noise_type = parts[2]
            noise_level = parts[3]
        else:
            noise_type = "unknown"
            noise_level = "unknown"
        
        for run_cfg in run_cfgs:
            run_name = run_cfg["name"]
            model_type = run_cfg["model"]
            
            # The run config usually has "fno_default" or "late_fusion_sparsity_sweep"
            # It may have fno or late_fusion in model_type
            
            try:
                eval_rows = evaluate_run_test(
                    run_cfg=run_cfg,
                    domains=("id", "od"),
                    use_best=True,
                    batch_size_test=500,
                )
                
                for r in eval_rows:
                    rows.append({
                        "experiment": exp_name,
                        "noise_type": noise_type,
                        "noise_level": noise_level,
                        "run_name": run_name,
                        "model": model_type,
                        "seed": run_cfg.get("seed", np.nan),
                        "domain": r.get("domain"),
                        "rmse": r.get("test_rmse", np.nan),
                    })
                print(f"OK: {run_name}")
            except Exception as e:
                failures.append({
                    "experiment": exp_name,
                    "noise_type": noise_type,
                    "noise_level": noise_level,
                    "run_name": run_name,
                    "model": model_type,
                    "seed": run_cfg.get("seed", np.nan),
                    "error": str(e)
                })
                print(f"FAILED: {run_name} -> {e}")

    df = pd.DataFrame(rows)
    fail_df = pd.DataFrame(failures)
    
    out_dir = Path("outputs/advection_noisy")
    out_dir.mkdir(exist_ok=True, parents=True)
    
    csv_path = out_dir / "advection_noisy_rmse.csv"
    df.to_csv(csv_path, index=False)
    df.to_csv(Path("outputs/advection_noisy_rmse.csv"), index=False)
    print(f"\nSaved {len(df)} evaluation rows to {csv_path}")
    
    if not fail_df.empty:
        fail_path = out_dir / "advection_noisy_failures.csv"
        fail_df.to_csv(fail_path, index=False)
        print(f"Saved {len(fail_df)} failures to {fail_path}")

if __name__ == "__main__":
    main()
