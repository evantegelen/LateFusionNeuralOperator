import pandas as pd
from typing import Dict, List, Optional


def _normalize_benchmark_key(value: object) -> str:
    """Normalize benchmark names like 'Reaction-Diffusion 1D' -> 'reactiondiffusion1d'."""
    text = str(value).strip().lower()
    # Keep only alphanumeric characters so spaces, hyphens, and underscores don't matter.
    return "".join(ch for ch in text if ch.isalnum())


def _normalize_pm_latex(value: object) -> str:
    """Convert any plus-minus variant to LaTeX '$\\pm$' in table cell strings."""
    text = str(value)
    text = text.replace("$\\pm$", "+-")
    text = text.replace("\\pm", "+-")
    text = text.replace("±", "+-")
    text = text.replace("+-", "$\\pm$")
    return text

def rmse_summary_to_grouped_latex(
    rmse_summary: pd.DataFrame,
    benchmark_order: Optional[List[str]] = None,
    model_order: Optional[List[str]] = None,
    benchmark_display: Optional[Dict[str, str]] = None,
    model_display: Optional[Dict[str, str]] = None,
    caption: str = (
        "RMSE comparison for all test cases evaluated on in-domain and out-domain settings. "
        "Lower is better and best performing model is indicated in bold. Results are reported as mean $\\pm$ standard deviation."
    ),
    label: str = "tab:rmse_all",
) -> str:
    """
    Convert a combined RMSE summary DataFrame into a grouped LaTeX table.

    Expected input columns:
    - Benchmark
    - Model
    - In-domain
    - Out-domain

    The values in In-domain and Out-domain should already be formatted strings such as
    "4.53e-1 +- 9.88e-2".
    """
    if benchmark_order is None:
        benchmark_order = [
            "advection",
            "burgers",
            "reactiondiffusion1d",
            "reactiondiffusion2d",
        ]

    if model_order is None:
        model_order = ["fno", "cape_fno", "late_fusion"]

    if benchmark_display is None:
        benchmark_display = {
            "advection": "1D Advection",
            "burgers": "1D Burgers",
            "reactiondiffusion1d": "1D Reaction-Diffusion",
            "reactiondiffusion2d": "2D Reaction-Diffusion",
        }

    if model_display is None:
        model_display = {
            "fno": "FNO",
            "cape_fno": "CAPE-FNO",
            "late_fusion": "Late Fusion",
        }

    required = {"Benchmark", "Model", "In-domain", "Out-domain"}
    missing = required.difference(rmse_summary.columns)
    if missing:
        raise ValueError(f"RMSE summary is missing required columns: {sorted(missing)}")

    df = rmse_summary.copy()
    df["benchmark_key"] = df["Benchmark"].map(_normalize_benchmark_key)
    df["model_key"] = df["Model"].astype(str).str.strip().str.lower().str.replace("-", "_", regex=False)
    norm_benchmark_order = [_normalize_benchmark_key(x) for x in benchmark_order]
    df = df[df["benchmark_key"].isin(norm_benchmark_order) & df["model_key"].isin(model_order)].copy()

    def _value_to_float(text: object) -> float:
        if not isinstance(text, str):
            return float("nan")
        cleaned = text.replace(" ", "")
        cleaned = cleaned.replace("$\\pm$", "+-").replace("\\pm", "+-").replace("±", "+-")
        left = cleaned.split("+-", 1)[0]
        try:
            return float(left)
        except ValueError:
            return float("nan")

    lines: List[str] = []
    row_end = r"\\"
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{lcc}")
    lines.append(r"\toprule")
    lines.append("Model & In-domain & Out-domain " + row_end)
    lines.append(r"\midrule")

    for benchmark_key in norm_benchmark_order:
        subset = df[df["benchmark_key"] == benchmark_key].copy()
        if subset.empty:
            continue

        display_lookup = {
            _normalize_benchmark_key(k): v for k, v in benchmark_display.items()
        }
        bench_name = display_lookup.get(benchmark_key, benchmark_key)
        in_values = subset["In-domain"].map(_value_to_float)
        out_values = subset["Out-domain"].map(_value_to_float)
        in_min = in_values.min(skipna=True)
        out_min = out_values.min(skipna=True)

        lines.append(rf"\multicolumn{{3}}{{l}}{{\textbf{{{bench_name}}}}} " + row_end)
        lines.append(r"\midrule")

        for model_key in model_order:
            row = subset[subset["model_key"] == model_key]
            if row.empty:
                continue

            model_name = model_display.get(model_key, model_key)
            in_text = _normalize_pm_latex(row["In-domain"].iloc[0])
            out_text = _normalize_pm_latex(row["Out-domain"].iloc[0])

            in_fmt = f"\\textbf{{{in_text}}}" if _value_to_float(in_text) == in_min else in_text
            out_fmt = f"\\textbf{{{out_text}}}" if _value_to_float(out_text) == out_min else out_text

            lines.append(f"{model_name} & {in_fmt} & {out_fmt} " + row_end)

        lines.append(r"\midrule")

    if lines and lines[-1] == r"\midrule":
        lines.pop()

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def all_metrics_summary_to_grouped_latex(
    metrics_summary: pd.DataFrame,
    benchmark_order: Optional[List[str]] = None,
    model_order: Optional[List[str]] = None,
    benchmark_display: Optional[Dict[str, str]] = None,
    model_display: Optional[Dict[str, str]] = None,
    metric_order: Optional[List[str]] = None,
    caption: str = "Metrics summary for all models and domains",
    label: str = "tab:metrics_all",
    model_groups: Optional[List[List[str]]] = None,
) -> str:
    """
    Convert an all-metrics summary DataFrame into a latex table with ID/OD splits.
    """
    if benchmark_order is None:
        benchmark_order = [
            "advection",
            "burgers",
            "reactiondiffusion1d",
            "shallowwater",
        ]

    if model_groups is None:
        if model_order is not None:
            model_groups = [list(model_order)]
        else:
            model_groups = [
                ["fno", "cape_fno", "hyper_fno", "late_fusion_fno"],
                ["cno", "late_fusion_cno"],
                ["deeponet", "late_fusion_deeponet"],
            ]
    model_order = [m for g in model_groups for m in g]

    if benchmark_display is None:
        benchmark_display = {
            "advection": "1D Advection",
            "burgers": "1D Burgers",
            "reactiondiffusion1d": "1D Reaction-diffusion",
            "shallowwater": "Shallow water",
        }

    # Used to extract the data from the DataFrame built by the notebook
    if model_display is not None:
        df_model_display = dict(model_display)
        latex_model_display = dict(model_display)
    else:
        df_model_display = {
            "fno": "FNO",
            "cape_fno": "CAPE-FNO",
            "hyper_fno": "Hyper-FNO",
            "late_fusion_fno": "LateFusion FNO",
            "cno": "CNO",
            "late_fusion_cno": "LateFusion CNO",
            "deeponet": "DeepOnet",
            "late_fusion_deeponet": "LateFusion DeepOnet",
        }
        latex_model_display = {
            "fno": "FNO",
            "cape_fno": "capeFNO",
            "hyper_fno": "hpFNO",
            "late_fusion_fno": "LateFusion FNO",
            "cno": "CNO",
            "late_fusion_cno": "LateFusion CNO",
            "deeponet": "DeepOnet",
            "late_fusion_deeponet": "LateFusion DeepOnet",
        }

    if metric_order is None:
        metric_order = ["RMSE", "nRMSE", "Max", "Boundary", "Conserved", "Fourier"]

    required = {"Benchmark", "Metric"}
    for model_key in model_order:
        required.add(f"{df_model_display[model_key]} ID")
        required.add(f"{df_model_display[model_key]} OD")

    df = metrics_summary.copy()
    for col in required:
        if col not in df.columns:
            df[col] = "-"

    df["benchmark_key"] = df["Benchmark"].map(_normalize_benchmark_key)
    df["metric_key"] = df["Metric"].astype(str).str.strip()
    norm_benchmark_order = [_normalize_benchmark_key(x) for x in benchmark_order]
    df = df[df["benchmark_key"].isin(norm_benchmark_order)].copy()

    def _value_to_float(text: object) -> float:
        if not isinstance(text, str):
            return float("nan")
        cleaned = text.replace(" ", "")
        cleaned = cleaned.replace("$\\pm$", "+-").replace("\\pm", "+-").replace("±", "+-")
        left = cleaned.split("+-", 1)[0]
        try:
            return float(left)
        except ValueError:
            return float("nan")

    row_end = r"\\"
    lines: List[str] = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    
    # Create col format with vertical lines
    group_cols = "|".join(["c" * len(g) for g in model_groups])
    col_str = f"l|{group_cols}"
    
    lines.append(rf"\begin{{tabular}}{{{col_str}}}")
    lines.append(r"\toprule")
    
    n_models = len(model_order)
    num_cols = 1 + n_models
    display_lookup = {
        _normalize_benchmark_key(k): v for k, v in benchmark_display.items()
    }

    for dom_idx, dom_name in enumerate(["In-domain (ID)", "Out-domain (OD)"]):
        if dom_idx > 0:
            lines.append(r"\midrule")
            lines.append(r"\midrule")
            
        # Domain header
        lines.append(rf"& \multicolumn{{{n_models}}}{{c}}{{{dom_name}}} {row_end}")
        
        # Model headers
        model_headers = ["Metric"]
        for m in model_order:
            model_headers.append(latex_model_display[m])
        lines.append(" & ".join(model_headers) + " " + row_end)
        lines.append(r"\midrule")

        for benchmark_key in norm_benchmark_order:
            subset = df[df["benchmark_key"] == benchmark_key].copy()
            if subset.empty:
                continue

            bench_name = display_lookup.get(benchmark_key, benchmark_key)
            lines.append(rf"\multicolumn{{{num_cols}}}{{l}}{{\textbf{{{bench_name}}}}} " + row_end)
            lines.append(r"\midrule")

            metric_lookup = {m: subset[subset["metric_key"] == m] for m in metric_order}
            ordered_metrics = [m for m in metric_order if not metric_lookup[m].empty]
            extra_metrics = [m for m in subset["metric_key"].tolist() if m not in metric_order]
            for em in extra_metrics:
                if em not in ordered_metrics:
                    ordered_metrics.append(em)

            for metric in ordered_metrics:
                row = metric_lookup.get(metric, pd.DataFrame())
                if row.empty:
                    row = subset[subset["metric_key"] == metric]
                if row.empty:
                    continue

                row_text = [metric]

                dom_key = "ID" if dom_idx == 0 else "OD"
                dom_values = []
                for m in model_order:
                    col_name = f"{df_model_display[m]} {dom_key}"
                    val_str = _normalize_pm_latex(row[col_name].iloc[0])
                    val_float = _value_to_float(val_str)
                    dom_values.append((val_str, val_float))
                
                # find overall min
                valid_floats = [v for s, v in dom_values if not pd.isna(v)]
                overall_min = min(valid_floats) if valid_floats else float('nan')
                
                # find group mins
                group_mins = []
                idx = 0
                for g in model_groups:
                    g_floats = [dom_values[idx+i][1] for i in range(len(g)) if not pd.isna(dom_values[idx+i][1])]
                    g_min = min(g_floats) if g_floats else float('nan')
                    group_mins.append(g_min)
                    idx += len(g)
                    
                # write cells
                idx = 0
                for g_idx, g in enumerate(model_groups):
                    for i in range(len(g)):
                        val_str, val_float = dom_values[idx]
                        if not pd.isna(overall_min) and val_float == overall_min:
                            row_text.append(f"\\textbf{{{val_str}}}")
                        elif not pd.isna(group_mins[g_idx]) and val_float == group_mins[g_idx]:
                            row_text.append(f"\\textit{{{val_str}}}")
                        else:
                            row_text.append(val_str)
                        idx += 1
                        
                lines.append(" & ".join(row_text) + " " + row_end)

            lines.append(r"\midrule")

    if lines and lines[-1] == r"\midrule":
        lines.pop()

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


def rmse_summary_to_model_centric_latex(
    rmse_summary: pd.DataFrame,
    benchmark_order: Optional[List[str]] = None,
    model_groups: Optional[List[List[str]]] = None,
    benchmark_display: Optional[Dict[str, str]] = None,
    model_display: Optional[Dict[str, str]] = None,
    caption: str = "RMSE results for 1D PDEs for in-domain and out-domain testing",
    label: str = "tab:rmse_model_centric",
) -> str:
    if benchmark_order is None:
        benchmark_order = [
            "advection",
            "burgers",
            "reactiondiffusion1d",
            "shallowwater",
        ]

    if model_groups is None:
        model_groups = [
            ["fno", "cape_fno", "hyper_fno", "late_fusion_fno"],
            ["cno", "late_fusion_cno"],
            ["deeponet", "late_fusion_deeponet"],
        ]

    if benchmark_display is None:
        benchmark_display = {
            "advection": "Advection",
            "burgers": "Burgers",
            "reactiondiffusion1d": "Reaction-diffusion",
            "shallowwater": "Shallow water",
        }

    if model_display is None:
        model_display = {
            "fno": "FNO",
            "cape_fno": "CapeFNO",
            "hyper_fno": "hpFNO",
            "late_fusion_fno": "LateFusion FNO",
            "cno": "CNO",
            "late_fusion_cno": "LateFusion CNO",
            "deeponet": "DeepOnet",
            "late_fusion_deeponet": "LateFusion DeepOnet",
        }

    df = rmse_summary.copy()
    df["benchmark_key"] = df["Benchmark"].map(_normalize_benchmark_key)
    df["model_key"] = df["Model"].astype(str).str.strip().str.lower().str.replace("-", "_", regex=False)
    
    # helper
    def _value_to_float(text: object) -> float:
        if not isinstance(text, str):
            return float("nan")
        cleaned = text.replace(" ", "")
        cleaned = cleaned.replace(r"$\pm$", "+-").replace(r"\pm", "+-").replace("±", "+-")
        left = cleaned.split("+-", 1)[0]
        try:
            return float(left)
        except ValueError:
            return float("nan")

    val_map = {}
    for _, row in df.iterrows():
        b = row["benchmark_key"]
        m = row["model_key"]
        val_map[(b, "ID", m)] = _value_to_float(row["In-domain"])
        val_map[(b, "OD", m)] = _value_to_float(row["Out-domain"])
        
    overall_best = {}
    group_best = {}
    for b in benchmark_order:
        for dom in ["ID", "OD"]:
            all_vals = []
            for g_idx, group in enumerate(model_groups):
                g_vals = []
                for m in group:
                    v = val_map.get((b, dom, m), float('nan'))
                    if not pd.isna(v):
                        g_vals.append((v, m))
                        all_vals.append((v, m))
                if g_vals:
                    best_v, best_m = min(g_vals, key=lambda x: x[0])
                    group_best[(b, dom, g_idx)] = best_v
            
            if all_vals:
                best_overall_v, _ = min(all_vals, key=lambda x: x[0])
                overall_best[(b, dom)] = best_overall_v

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    
    col_def = "l" + "cc" * len(benchmark_order)
    lines.append(rf"\begin{{tabular}}{{{col_def}}}")
    lines.append(r"\toprule")
    
    h1 = ["Model"]
    for b in benchmark_order:
        b_name = benchmark_display.get(b, b)
        h1.append(rf"\multicolumn{{2}}{{c}}{{{b_name}}}")
    lines.append(" & ".join(h1) + r" \\")
    
    h2 = [""]
    for _ in benchmark_order:
        h2.append("ID")
        h2.append("OD")
    lines.append(" & ".join(h2) + r" \\")
    lines.append(r"\midrule")
    
    for g_idx, group in enumerate(model_groups):
        for m in group:
            m_name = model_display.get(m, m)
            row_cells = [m_name]
            for b in benchmark_order:
                subset = df[(df["benchmark_key"] == b) & (df["model_key"] == m)]
                if subset.empty:
                    row_cells.extend(["-", "-"])
                    continue
                    
                in_str = _normalize_pm_latex(subset["In-domain"].iloc[0])
                out_str = _normalize_pm_latex(subset["Out-domain"].iloc[0])
                
                in_v = val_map.get((b, "ID", m), float('nan'))
                out_v = val_map.get((b, "OD", m), float('nan'))
                
                fmt_in = in_str
                if not pd.isna(in_v):
                    if in_v == overall_best.get((b, "ID")):
                        fmt_in = rf"\textbf{{{fmt_in}}}"
                    elif in_v == group_best.get((b, "ID", g_idx)):
                        fmt_in = rf"\textit{{{fmt_in}}}"
                row_cells.append(fmt_in)
                
                fmt_out = out_str
                if not pd.isna(out_v):
                    if out_v == overall_best.get((b, "OD")):
                        fmt_out = rf"\textbf{{{fmt_out}}}"
                    elif out_v == group_best.get((b, "OD", g_idx)):
                        fmt_out = rf"\textit{{{fmt_out}}}"
                row_cells.append(fmt_out)
                
            lines.append(" & ".join(row_cells) + r" \\")
            
        if g_idx < len(model_groups) - 1:
            lines.append(r"\midrule")
            
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    
    return "\n".join(lines)




def rmse_summary_to_stacked_latex(
    rmse_summary: pd.DataFrame,
    benchmark_order: list,
    model_order: list,
    benchmark_display: dict,
    model_display: dict,
) -> str:
    df = rmse_summary.copy()
    df["benchmark_key"] = df["Benchmark"].map(_normalize_benchmark_key)
    df["model_key"] = df["Model"].astype(str).str.strip().str.lower().str.replace("-", "_", regex=False)
    
    def _value_to_float(text: object) -> float:
        if not isinstance(text, str): return float("nan")
        cleaned = text.replace(" ", "").replace(r"$\pm$", "+-").replace(r"\pm", "+-").replace("±", "+-")
        left = cleaned.split("+-", 1)[0]
        try: return float(left)
        except ValueError: return float("nan")

    val_map = {}
    for _, row in df.iterrows():
        b = row["benchmark_key"]
        m = row["model_key"]
        val_map[(b, "ID", m)] = _value_to_float(row["In-domain"])
        val_map[(b, "OD", m)] = _value_to_float(row["Out-domain"])
        
    overall_best = {}
    for b in benchmark_order:
        for dom in ["ID", "OD"]:
            all_vals = []
            for m in model_order:
                v = val_map.get((b, dom, m), float('nan'))
                if not pd.isna(v): all_vals.append(v)
            if all_vals:
                overall_best[(b, dom)] = min(all_vals)

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\midsize")
    lines.append(r"\setlength{\tabcolsep}{6pt}")
    lines.append(r"\caption{RMSE comparison for the 2D reaction-diffusion and shallow-water test cases evaluated on in-domain (ID) and out-domain (OD) settings. Lower is better and best performing model is indicated in bold. Results are reported as mean $\pm$ standard deviation.}")
    lines.append(r"\label{tab:rmse_rd_only}")
    lines.append(r"\begin{tabular}{lcc}")
    lines.append(r"\toprule")
    
    for i, b in enumerate(benchmark_order):
        if i > 0:
            lines.append(r"\midrule")
            lines.append(rf" & \multicolumn{{2}}{{c}}{{{benchmark_display.get(b, b)}}} \\")
        else:
            lines.append(rf"Model & \multicolumn{{2}}{{c}}{{{benchmark_display.get(b, b)}}} \\")
        
        lines.append(r" & ID & OD \\")
        lines.append(r"\midrule")
        
        for m in model_order:
            subset = df[(df["benchmark_key"] == b) & (df["model_key"] == m)]
            if subset.empty:
                lines.append(f"{model_display.get(m, m)} & - & - \\")
                continue
            
            in_str = _normalize_pm_latex(subset["In-domain"].iloc[0])
            out_str = _normalize_pm_latex(subset["Out-domain"].iloc[0])
            in_v = val_map.get((b, "ID", m), float('nan'))
            out_v = val_map.get((b, "OD", m), float('nan'))
            
            fmt_in = rf"\textbf{{{in_str}}}" if not pd.isna(in_v) and in_v == overall_best.get((b, "ID")) else in_str
            fmt_out = rf"\textbf{{{out_str}}}" if not pd.isna(out_v) and out_v == overall_best.get((b, "OD")) else out_str
            
            lines.append(fr"{model_display.get(m, m)} & {fmt_in} & {fmt_out} \\")
            
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def all_metrics_summary_to_grouped_latex_2d(
    metrics_summary: pd.DataFrame,
    benchmark_order: list,
    model_order: list,
    benchmark_display: dict,
    model_display: dict,
    metric_order: list = ["RMSE", "nRMSE", "Max", "Boundary", "Conserved", "Fourier"]
) -> str:
    df_model_display = model_display
    latex_model_display = model_display
    
    required = {"Benchmark", "Metric"}
    for model_key in model_order:
        required.add(f"{df_model_display[model_key]} ID")
        required.add(f"{df_model_display[model_key]} OD")

    df = metrics_summary.copy()
    for col in required:
        if col not in df.columns:
            df[col] = "-"

    df["benchmark_key"] = df["Benchmark"].map(_normalize_benchmark_key)
    df["metric_key"] = df["Metric"].astype(str).str.strip()
    norm_benchmark_order = [_normalize_benchmark_key(x) for x in benchmark_order]
    df = df[df["benchmark_key"].isin(norm_benchmark_order)].copy()

    def _value_to_float(text: object) -> float:
        if not isinstance(text, str): return float("nan")
        cleaned = text.replace(" ", "").replace(r"$\pm$", "+-").replace(r"\pm", "+-").replace("±", "+-")
        left = cleaned.split("+-", 1)[0]
        try: return float(left)
        except ValueError: return float("nan")

    row_end = r"\\"
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Metrics summary for 2D models and domains}")
    lines.append(r"\label{tab:metrics_2d_all}")
    
    col_str = "l|" + "c" * len(model_order)
    lines.append(rf"\begin{{tabular}}{{{col_str}}}")
    lines.append(r"\toprule")
    
    n_models = len(model_order)
    num_cols = 1 + n_models
    display_lookup = { _normalize_benchmark_key(k): v for k, v in benchmark_display.items() }

    for dom_idx, dom_name in enumerate(["In-domain (ID)", "Out-domain (OD)"]):
        if dom_idx > 0:
            lines.append(r"\midrule")
            lines.append(r"\midrule")
            
        lines.append(rf"& \multicolumn{{{n_models}}}{{c}}{{{dom_name}}} {row_end}")
        
        model_headers = ["Metric"] + [latex_model_display[m] for m in model_order]
        lines.append(" & ".join(model_headers) + " " + row_end)
        lines.append(r"\midrule")

        for benchmark_key in norm_benchmark_order:
            subset = df[df["benchmark_key"] == benchmark_key].copy()
            if subset.empty: continue

            bench_name = display_lookup.get(benchmark_key, benchmark_key)
            lines.append(rf"\multicolumn{{{num_cols}}}{{l}}{{\textbf{{{bench_name}}}}} " + row_end)
            lines.append(r"\midrule")

            metric_lookup = {m: subset[subset["metric_key"] == m] for m in metric_order}
            ordered_metrics = [m for m in metric_order if not metric_lookup[m].empty]
            extra_metrics = [m for m in subset["metric_key"].tolist() if m not in metric_order]
            for em in extra_metrics:
                if em not in ordered_metrics: ordered_metrics.append(em)

            for metric in ordered_metrics:
                row = metric_lookup.get(metric, pd.DataFrame())
                if row.empty: row = subset[subset["metric_key"] == metric]
                if row.empty: continue

                row_text = [metric]
                dom_key = "ID" if dom_idx == 0 else "OD"
                dom_values = []
                for m in model_order:
                    col_name = f"{df_model_display[m]} {dom_key}"
                    if col_name in row.columns:
                        val_str = _normalize_pm_latex(row[col_name].iloc[0])
                    else:
                        val_str = "-"
                    val_float = _value_to_float(val_str)
                    dom_values.append((val_str, val_float))
                
                valid_floats = [v for s, v in dom_values if not pd.isna(v)]
                overall_min = min(valid_floats) if valid_floats else float('nan')
                
                for val_str, val_float in dom_values:
                    if not pd.isna(overall_min) and val_float == overall_min:
                        row_text.append(fr"\textbf{{{val_str}}}")
                    else:
                        row_text.append(val_str)
                        
                lines.append(" & ".join(row_text) + " " + row_end)
            lines.append(r"\midrule")

    if lines and lines[-1] == r"\midrule": lines.pop()
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)
