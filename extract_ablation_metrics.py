import os
import re
import csv
import numpy as np
from scipy import stats
from collections import defaultdict

BASE_DIR = "/home/rzuo02/work/MASIA/jobs/03-25-2026"
OUTPUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ablation_metrics_summary.csv")
CI_LEVEL = 0.80
LATEX_ENV_COLS = [
    ("Hallway", "hallway"),
    ("Hallway_Grp", "hallway_group"),
    ("TJ", "traffic_junction"),
    ("TJ_Hard", "traffic_junction_hard"),
    ("Terran_10v10", "sc2_terran_10_vs_10"),
    ("MMM2", "sc2_MMM2"),
    ("Corridor", "sc2_corridor"),
    ("10b_vs_1r", "sc2_1o_10b_vs_1r"),
    ("2r_vs_4r", "sc2_1o_2r_vs_4r"),
    ("Zerg_10v10", "sc2_zerg_10_vs_10"),
]


def ci80(vals):
    n = len(vals)
    mean = np.mean(vals)
    if n <= 1:
        return mean, 0.0
    se = stats.sem(vals)
    ci = se * stats.t.ppf((1 + CI_LEVEL) / 2, n - 1)
    return mean, ci


def fmt_float(val):
    if val is None:
        return ""
    return f"{val:.4f}"


def split_ablation_and_env(exp_name):
    env_keys = sorted([env for _, env in LATEX_ENV_COLS], key=len, reverse=True)
    for env_key in env_keys:
        suffix = "_" + env_key
        if exp_name.endswith(suffix):
            return exp_name[: -len(suffix)], env_key
    return exp_name, None


def ablation_label(ablation_key):
    if ablation_key.startswith("ablation_"):
        return ablation_key[len("ablation_"):]
    return ablation_key


def latex_metric_cell(stat):
    if stat is None:
        return "$-$"
    mean, ci = stat
    return f"${mean:.4f} \\pm {ci:.4f}$"


def extract_wandb_summary(filepath):
    """Extract metrics from the wandb 'Run summary' block at the end of info.err."""
    with open(filepath) as f:
        content = f.read()

    # Find the Run summary block
    summary_match = re.search(r"wandb: Run summary:(.*?)(?:wandb: $|\nwandb: \n)", content, re.DOTALL)
    if not summary_match:
        return None

    block = summary_match.group(1)
    metrics = {}
    for m in re.finditer(r"wandb:\s+([\w]+)\s+([-\d.eE+]+)", block):
        key = m.group(1)
        try:
            metrics[key] = float(m.group(2))
        except ValueError:
            pass
    return metrics


# Collect results: {exp_name: {env: {seed_path: metrics}}}
# Parse exp dirs into (ablation_type, env)
results = defaultdict(lambda: defaultdict(dict))

for exp_dir in sorted(os.listdir(BASE_DIR)):
    exp_path = os.path.join(BASE_DIR, exp_dir)
    if not os.path.isdir(exp_path):
        continue

    # Walk through batch_id/seed_* subdirs
    for batch_id in os.listdir(exp_path):
        batch_path = os.path.join(exp_path, batch_id)
        if not os.path.isdir(batch_path):
            continue
        for seed_dir in os.listdir(batch_path):
            seed_path = os.path.join(batch_path, seed_dir)
            info_err = os.path.join(seed_path, "info.err")
            if not os.path.isfile(info_err):
                continue
            metrics = extract_wandb_summary(info_err)
            if metrics:
                results[exp_dir][seed_dir] = metrics
            else:
                print(f"  WARNING: no wandb summary found in {info_err}")

# Print results
print("=" * 110)
print("{:<55} {:>22} {:>18} {:>18}".format("Experiment", "test_battle_won_mean", "comm_l0_norm", "test_return_mean"))
print("{:<55} {:>22} {:>18} {:>18}".format("", r"mean \pm CI", r"mean \pm CI", r"mean \pm CI"))
print("=" * 110)

for exp_name in sorted(results.keys()):
    seed_data = results[exp_name]
    print(f"\n--- {exp_name} ({len(seed_data)} seeds) ---")

    test_won_vals = []
    comm_l0_vals = []
    test_return_vals = []

    for seed, metrics in sorted(seed_data.items()):
        twm = metrics.get("test_battle_won_mean")
        cl0 = metrics.get("comm_l0_norm")
        trm = metrics.get("test_return_mean")
        print(f"  {seed:>8}: test_won={twm}, comm_l0={cl0}, test_return={trm}")

        if twm is not None:
            test_won_vals.append(twm)
        if cl0 is not None:
            comm_l0_vals.append(cl0)
        if trm is not None:
            test_return_vals.append(trm)

    if test_won_vals:
        mean, ci = ci80(test_won_vals)
        print(f"  >> test_battle_won_mean:  {mean:.4f} +/- {ci:.4f}  (n={len(test_won_vals)})")
    if comm_l0_vals:
        mean, ci = ci80(comm_l0_vals)
        print(f"  >> comm_l0_norm:          {mean:.4f} +/- {ci:.4f}  (n={len(comm_l0_vals)})")
    if test_return_vals:
        mean, ci = ci80(test_return_vals)
        print(f"  >> test_return_mean:      {mean:.4f} +/- {ci:.4f}  (n={len(test_return_vals)})")

print("\n" + "=" * 110)
print("\n\nSUMMARY TABLE (copy-friendly)")
print("=" * 110)
print("{:<55} {:>22} {:>22} {:>22}".format("Experiment", r"test_won (mean\pm CI)", r"comm_l0 (mean\pm CI)", r"test_ret (mean\pm CI)"))
print("-" * 110)

summary_rows = []
ablation_env_twm_stats = defaultdict(dict)
ablation_env_cl0_stats = defaultdict(dict)

for exp_name in sorted(results.keys()):
    seed_data = results[exp_name]
    twm_vals = [m.get("test_battle_won_mean") for m in seed_data.values() if m.get("test_battle_won_mean") is not None]
    cl0_vals = [m.get("comm_l0_norm") for m in seed_data.values() if m.get("comm_l0_norm") is not None]
    trm_vals = [m.get("test_return_mean") for m in seed_data.values() if m.get("test_return_mean") is not None]

    twm_mean, twm_ci = ci80(twm_vals) if twm_vals else (None, None)
    cl0_mean, cl0_ci = ci80(cl0_vals) if cl0_vals else (None, None)
    trm_mean, trm_ci = ci80(trm_vals) if trm_vals else (None, None)

    twm_str = f"{twm_mean:.4f} \\pm {twm_ci:.4f}" if twm_vals else "N/A"
    cl0_str = f"{cl0_mean:.4f} \\pm {cl0_ci:.4f}" if cl0_vals else "N/A"
    trm_str = f"{trm_mean:.4f} \\pm {trm_ci:.4f}" if trm_vals else "N/A"

    print(f"{exp_name:<55} {twm_str:>22} {cl0_str:>22} {trm_str:>22}")

    ablation_key, env_key = split_ablation_and_env(exp_name)
    if env_key is not None:
        if twm_mean is not None:
            ablation_env_twm_stats[ablation_key][env_key] = (twm_mean, twm_ci)
        if cl0_mean is not None:
            ablation_env_cl0_stats[ablation_key][env_key] = (cl0_mean, cl0_ci)

    summary_rows.append({
        "experiment": exp_name,
        "test_battle_won_mean": fmt_float(twm_mean),
        "test_battle_won_ci80": fmt_float(twm_ci),
        "test_battle_won_n": len(twm_vals),
        "comm_l0_norm_mean": fmt_float(cl0_mean),
        "comm_l0_norm_ci80": fmt_float(cl0_ci),
        "comm_l0_norm_n": len(cl0_vals),
        "test_return_mean": fmt_float(trm_mean),
        "test_return_ci80": fmt_float(trm_ci),
        "test_return_n": len(trm_vals),
    })

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "experiment",
            "test_battle_won_mean",
            "test_battle_won_ci80",
            "test_battle_won_n",
            "comm_l0_norm_mean",
            "comm_l0_norm_ci80",
            "comm_l0_norm_n",
            "test_return_mean",
            "test_return_ci80",
            "test_return_n",
        ],
    )
    writer.writeheader()
    writer.writerows(summary_rows)

print("\n\nLATEX ROWS (test_battle_won_mean, 80% CI)")
header = "Ablation & " + " & ".join(col_name for col_name, _ in LATEX_ENV_COLS) + r" \\"
print(header)
for ablation_key in sorted(ablation_env_twm_stats.keys()):
    row_cells = [latex_metric_cell(ablation_env_twm_stats[ablation_key].get(env_key)) for _, env_key in LATEX_ENV_COLS]
    print(ablation_label(ablation_key) + " & " + " & ".join(row_cells) + r" \\")

print("\nLATEX ROWS (comm_l0_norm, 80% CI)")
print(header)
for ablation_key in sorted(ablation_env_cl0_stats.keys()):
    row_cells = [latex_metric_cell(ablation_env_cl0_stats[ablation_key].get(env_key)) for _, env_key in LATEX_ENV_COLS]
    print(ablation_label(ablation_key) + " & " + " & ".join(row_cells) + r" \\")

print(f"\nSaved CSV to: {OUTPUT_CSV}")
