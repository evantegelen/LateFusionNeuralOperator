from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
import json
import re

SHARED_BY_DIM = {
    "1d": {
        "model": {
            "modes": 16,
            "width": 64,
        },
        "data": {
            "batch_size_train": 700,
            "batch_size_test": 50,
        },
    },
    "2d": {
        "model": {
            "modes": 12,
            "width": 32,
        },
        "data": {
            "batch_size_train": 150,
            "batch_size_test": 5,
        },
    },
}

MODEL_SPECIFIC = {
    "fno": {},
    "early_fusion_fno": {},
    "cno": {},
    "hyper_fno": {},
    "late_fusion": {
        "num_hidden": 4,
        "sparsity_weight": 1e-4,
    },
    "cape_fno": {
        "embedding_weight": 1e-4,
    },
    "deeponet": {
        "branch_hidden": 128,
        "trunk_hidden": 128,
        "branch_layers": 4,
        "trunk_layers": 2,
        "latent_features": 128,
    },
    "imooe": {
        "n_layers": 4,
        "spatial_size": 64,
        "corr_dim": 32,
        "use_residual": True,
    },
}

EQUATION_CONFIGS = {
        "Advection": {
            "dim": "1d",
            "num_variables": 1,
            "num_parameters": 1,
            "periodic": True,
        },
        "Burgers": {
            "dim": "1d",
            "num_variables": 1,
            "num_parameters": 1,
            "periodic": True,
        },
        "ReactionDiffusion_1D": {
            "dim": "1d",
            "num_variables": 1,
            "num_parameters": 2,
            "periodic": True,
        },
        "ReactionDiffusion_2D": {
            "dim": "2d",
            "num_variables": 2,
            "num_parameters": 1,
            "periodic": False,
            "padding": 2,
        },
        "ShallowWater_1D": {
            "dim": "1d",
            "num_variables": 2,   # h (height) and hu (momentum)
            "num_parameters": 1,  # friction γ
            "periodic": False,
            "padding": 2,
        },
        "ShallowWater_2D": {
            "dim": "2d",
            "num_variables": 1,   # h
            "num_parameters": 1,  # friction γ
            "periodic": False,
            "padding": 2,
        },
    }

def build_configs(equation: str, model_name: str):
    # Map case-insensitively to matching equation name
    eq_map = {k.lower(): k for k in EQUATION_CONFIGS.keys()}
    if equation.lower() in eq_map:
        equation = eq_map[equation.lower()]
        
    # Map resolved model names back to base model names
    resolved_to_base = {
        "fno1d": "fno",
        "early_fusion_fno1d": "early_fusion_fno",
        "fno2d": "fno",
        "cno1d": "cno",
        "late_fusion_fno1d": "late_fusion",
        "late_fusion_fno2d": "late_fusion",
        "cape_fno1d": "cape_fno",
        "cape_fno2d": "cape_fno",
        "hyper_fno1d": "hyper_fno",
        "hyper_fno2d": "hyper_fno",
        "deeponet1d": "deeponet",
        "imooe2d": "imooe",
    }
    if model_name in resolved_to_base:
        model_name = resolved_to_base[model_name]

    if equation not in EQUATION_CONFIGS:
        raise ValueError(f"Unknown equation: {equation}")
    if model_name not in MODEL_SPECIFIC:
        raise ValueError(f"Unknown model: {model_name}")

    eq_cfg = EQUATION_CONFIGS[equation]
    dim_cfg = SHARED_BY_DIM[eq_cfg["dim"]]

    model_name_map = {
        ("fno", "1d"): "fno1d",
        ("early_fusion_fno", "1d"): "early_fusion_fno1d",
        ("fno", "2d"): "fno2d",
        ("cno", "1d"): "cno1d",
        ("late_fusion", "1d"): "late_fusion_fno1d",
        ("late_fusion", "2d"): "late_fusion_fno2d",
        ("cape_fno", "1d"): "cape_fno1d",
        ("cape_fno", "2d"): "cape_fno2d",
        ("hyper_fno", "1d"): "hyper_fno1d",
        ("hyper_fno", "2d"): "hyper_fno2d",
        ("deeponet", "1d"): "deeponet1d",
        ("imooe", "2d"): "imooe2d",
    }

    resolved_model_name = model_name_map.get((model_name, eq_cfg["dim"]))
    
    # only add dim shared model args for models that use them
    shared_model_args = dim_cfg["model"] if model_name in {"fno", "early_fusion_fno", "late_fusion", "cape_fno", "hyper_fno", "imooe"} else {}

    model_config = {
        **shared_model_args,
        **MODEL_SPECIFIC[model_name],
        "num_variables": eq_cfg["num_variables"],
        "num_parameters": eq_cfg["num_parameters"],
    }

    # deeponet needs resolution (= number of spatial grid points, default 128)
    if model_name == "deeponet":
        model_config.setdefault("resolution", 128)

    if "padding" in eq_cfg:
        model_config["padding"] = eq_cfg["padding"]

    datamodule_config = {
        "data_dir": "data/" + equation,
        "equation": equation,
        **dim_cfg["data"],
        "num_workers": 0,
    }

    return resolved_model_name, model_config, datamodule_config

def _deep_merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _set_by_dot_path(target: dict, dot_path: str, value):
    cur = target
    parts = dot_path.split(".")
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def _slug(v) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(v))


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    if path.suffix.lower() in [".yaml", ".yml"]:
        try:
            import yaml
        except ImportError as e:
            raise ImportError("PyYAML is required. Install with: pip install pyyaml") from e
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))

    raise ValueError("Unsupported config format. Use .yaml/.yml or .json")


def _ensure_seed_list(seeds):
    if seeds is None:
        return [0]
    if isinstance(seeds, list):
        return seeds
    return [seeds]


def _expand_sweep(base_cfg: dict, sweep: dict) -> list[tuple[str, dict]]:
    if not sweep:
        return [("", base_cfg)]

    keys = list(sweep.keys())
    values_product = product(*(sweep[k] for k in keys))
    out = []

    for combo in values_product:
        cfg = deepcopy(base_cfg)
        parts = []
        for k, v in zip(keys, combo):
            _set_by_dot_path(cfg, k, v)
            parts.append(f"{k.split('.')[-1]}-{_slug(v)}")
        out.append(("_".join(parts), cfg))

    return out


def build_run_plan(cfg: dict) -> list[dict]:
    """
    Returns a flat list of resolved runs:
    {
      name, experiment_name, equation, seed, model, model_overrides, training, output_dir
    }
    """
    experiment_name = cfg.get("experiment_name", "experiment")
    equation = cfg["equation"]
    seeds = _ensure_seed_list(cfg.get("seeds", [0]))
    output_dir = cfg.get("output_dir", "outputs")
    shared_data = cfg.get("shared", {}).get("data", {})

    runs = []

    # Single config format
    if "experiments" not in cfg:
        model_type = cfg["model"]["type"]
        model_params = cfg["model"].get("params", {})
        training = cfg.get("training", {})
        data_overrides = cfg.get("data", {})

        for seed in seeds:
            runs.append(
                {
                    "name": f"{experiment_name}_seed{seed}",
                    "exp_name": cfg.get("name", model_type),
                    "experiment_name": experiment_name,
                    "equation": equation,
                    "seed": int(seed),
                    "model": model_type,
                    "model_overrides": model_params,
                    "data_overrides": data_overrides,
                    "training": training,
                    "output_dir": output_dir,
                }
            )
        return runs

    # Benchmark config format
    shared_model_params = cfg.get("shared", {}).get("model", {}).get("params", {})
    shared_training = cfg.get("shared", {}).get("training", {})

    for exp in cfg.get("experiments", []):
        exp_name = exp["name"]
        exp_model_type = exp["model"]["type"]
        exp_model_params = _deep_merge(shared_model_params, exp["model"].get("params", {}))
        exp_training = _deep_merge(shared_training, exp.get("training", {}))
        exp_data = _deep_merge(shared_data, exp.get("data", {}))

        base = {
            "model": {"params": exp_model_params},
            "training": exp_training,
            "data": exp_data,
        }

        for sweep_suffix, expanded in _expand_sweep(base, exp.get("sweep", {})):
            run_stem = f"{experiment_name}_{exp_name}"
            if sweep_suffix:
                run_stem += f"_{sweep_suffix}"

            for seed in seeds:
                runs.append(
                    {
                        "name": f"{run_stem}_seed{seed}",
                        "exp_name": exp_name,
                        "experiment_name": experiment_name,
                        "equation": equation,
                        "seed": int(seed),
                        "model": exp_model_type,
                        "model_overrides": expanded["model"]["params"],
                        "data_overrides": expanded["data"],
                        "training": expanded["training"],
                        "output_dir": output_dir,
                    }
                )

    return runs

