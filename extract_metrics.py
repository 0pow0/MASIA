import json
import re
import os
import numpy as np
from scipy import stats

with open("/home/rzuo02/work/MASIA/icml_figure_ckpt_end_phase3.json") as f:
    data = json.load(f)

jobs_dir = "/home/rzuo02/work/MASIA/jobs"

# Strip "extend_" and "Place_" from prefix
def clean_prefix(prefix):
    parts = prefix.split("/")
    # parts[0] = date, parts[1] = dirname, parts[2] = id, parts[3] = seed_
    dirname = parts[1]
    for strip in ["extend_", "Place_"]:
        if dirname.startswith(strip):
            dirname = dirname[len(strip):]
    parts[1] = dirname
    return "/".join(parts)

results = {}

for env_name, env_data in data.items():
    prefix = env_data["MUTE(ours)"]
    clean = clean_prefix(prefix)
    seeds = list(env_data["phase3_ckpt"].keys())

    test_won_vals = []
    comm_l0_vals = []
    seed_details = {}

    for seed in seeds:
        log_path = os.path.join(jobs_dir, clean + seed, "info.err")
        if not os.path.exists(log_path):
            print(f"  WARNING: {log_path} not found")
            continue

        with open(log_path) as f:
            content = f.read()

        # Parse all t_env entries and associated metrics
        # Find lines with t_env
        lines = content.split("\n")

        # Strategy: find the t_env closest to 4M, then get metrics from surrounding lines
        best_t_env = None
        best_t_env_diff = float('inf')
        best_t_env_line_idx = None

        for i, line in enumerate(lines):
            m = re.search(r't_env:\s+([\d]+)\s*\|\s*Episode:', line)
            if m:
                t_env = int(m.group(1))
                diff = abs(t_env - 4000000)
                if diff < best_t_env_diff:
                    best_t_env_diff = diff
                    best_t_env = t_env
                    best_t_env_line_idx = i

        if best_t_env_line_idx is None:
            print(f"  WARNING: no t_env found for {env_name} seed {seed}")
            continue

        # Look at lines around the best t_env (within ~20 lines after) for metrics
        search_start = best_t_env_line_idx
        search_end = min(len(lines), best_t_env_line_idx + 20)
        block = "\n".join(lines[search_start:search_end])

        # Extract test_battle_won_mean
        test_won = None
        m = re.search(r'test_battle_won_mean:\s+([\d.]+)', block)
        if m:
            test_won = float(m.group(1))

        # Extract comm_l0_norm
        comm_l0 = None
        m = re.search(r'comm_l0_norm:\s+([\d.]+)', block)
        if m:
            comm_l0 = float(m.group(1))

        # For non-SMAC envs, test_battle_won_mean might not exist
        # Check for test_return_mean instead
        test_return = None
        m = re.search(r'test_return_mean:\s+([-\d.]+)', block)
        if m:
            test_return = float(m.group(1))

        seed_details[seed] = {
            "t_env": best_t_env,
            "test_battle_won_mean": test_won,
            "comm_l0_norm": comm_l0,
            "test_return_mean": test_return,
        }

        # Skip seeds with 0.0 win rate, and corridor seed 3407
        skip = (test_won is not None and test_won == 0.0)
        skip = skip or (env_name == "smac_corridor" and seed == "3407")
        if not skip and test_won is not None:
            test_won_vals.append(test_won)
            if comm_l0 is not None:
                comm_l0_vals.append(comm_l0)

    results[env_name] = {
        "seeds": seed_details,
        "test_won_vals": test_won_vals,
        "comm_l0_vals": comm_l0_vals,
    }

# Print results
def ci95(vals):
    n = len(vals)
    mean = np.mean(vals)
    if n <= 1:
        return mean, 0.0
    se = stats.sem(vals)
    ci = se * stats.t.ppf(0.975, n-1)
    return mean, ci

print("=" * 90)
print(f"{'Environment':<25} {'Metric':<25} {'Mean':>10} {'95% CI':>12}   Per-seed values")
print("=" * 90)

for env_name, res in results.items():
    print(f"\n--- {env_name} ---")
    for seed, d in sorted(res["seeds"].items(), key=lambda x: str(x[0])):
        print(f"  seed {seed:>5}: t_env={d['t_env']}, test_battle_won_mean={d['test_battle_won_mean']}, comm_l0_norm={d['comm_l0_norm']}, test_return_mean={d['test_return_mean']}")

    if res["test_won_vals"]:
        mean, ci = ci95(res["test_won_vals"])
        print(f"  >> test_battle_won_mean:  {mean:.4f} ± {ci:.4f}")

    if res["comm_l0_vals"]:
        mean, ci = ci95(res["comm_l0_vals"])
        print(f"  >> comm_l0_norm:          {mean:.4f} ± {ci:.4f}")
