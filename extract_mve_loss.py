import json
import re
import os
import numpy as np
from scipy import stats

with open("/home/rzuo02/work/MASIA/icml_wandb_prefix.json") as f:
    data = json.load(f)["ENV_PREFIXES"]

jobs_dir = "/home/rzuo02/work/MASIA/jobs"

METRICS = ["mve_loss", "sparsity_loss"]

# Strip "extend_" and "Place_" from prefix
def clean_prefix(prefix):
    parts = prefix.split("/")
    dirname = parts[1]
    for strip in ["extend_", "Place_"]:
        if dirname.startswith(strip):
            dirname = dirname[len(strip):]
    parts[1] = dirname
    return "/".join(parts)

def ci95(vals):
    n = len(vals)
    mean = np.mean(vals)
    if n <= 1:
        return mean, 0.0
    se = stats.sem(vals)
    ci = se * stats.t.ppf(0.975, n - 1)
    return mean, ci

def extract_metric(content, metric_name):
    """Extract a metric value: try wandb summary first, then fall back to last tab-separated occurrence."""
    # wandb summary line: "wandb:        sparsity_loss 0.03532"
    m = re.search(rf"wandb:\s+{metric_name}\s+([\d.]+)", content)
    if m:
        return float(m.group(1))
    # Fall back to the last occurrence in tab-separated metrics: "mve_loss:                  0.1377"
    matches = re.findall(rf"{metric_name}:\s+([\d.]+)", content)
    if matches:
        return float(matches[-1])
    return None

seeds = ["0", "1", "2", "42", "3407"]

results = {}

for env_name, env_methods in data.items():
    prefix = env_methods.get("MUTE(ours)")
    if prefix is None:
        continue

    clean = clean_prefix(prefix)
    env_result = {m: {"seeds": {}, "vals": []} for m in METRICS}

    for seed in seeds:
        log_path = os.path.join(jobs_dir, clean + seed, "info.err")
        if not os.path.exists(log_path):
            print(f"  WARNING: {log_path} not found")
            continue

        with open(log_path) as f:
            content = f.read()

        for metric in METRICS:
            val = extract_metric(content, metric)
            if val is not None:
                env_result[metric]["seeds"][seed] = val
                env_result[metric]["vals"].append(val)
            else:
                print(f"  WARNING: {metric} not found for {env_name} seed {seed}")

    results[env_name] = env_result

# Print results
for metric in METRICS:
    print()
    print("=" * 80)
    print(f"  {metric}")
    print("=" * 80)
    print(f"{'Environment':<25} {'Mean':>10} {'95% CI':>12}   Per-seed values")
    print("-" * 80)

    for env_name, env_result in results.items():
        res = env_result[metric]
        if not res["vals"]:
            print(f"{env_name:<25}  (no data)")
            continue

        mean, ci = ci95(res["vals"])
        seed_str = ", ".join(f"s{s}={v:.5f}" for s, v in sorted(res["seeds"].items(), key=lambda x: str(x[0])))
        print(f"{env_name:<25} {mean:>10.5f} {ci:>10.5f}   {seed_str}")
