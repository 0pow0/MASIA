import json
import re
import os
import glob
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

with open("/home/rzuo02/work/MASIA/icml_wandb_prefix.json") as f:
    data = json.load(f)

JOBS_DIR = "/home/rzuo02/work/MASIA/jobs"

METHOD_DIR_OVERRIDE = {
    "IC3Net": "/home/rzuo02/work/IC3Net/jobs",
    "TarMAC": "/home/rzuo02/work/tarmac/jobs",
    "MAIC": "/home/rzuo02/work/MAIC/jobs",
    "SMS": "/home/rzuo02/work/SMS/jobs",
    "MAPPO": "/home/rzuo02/work/mappo/on-policy/jobs",
}

# Methods that never communicate
NO_COMM_METHODS = {"QMIX", "MAPPO"}
# Methods that always communicate (no gating)
ALWAYS_COMM_METHODS = {"MASIA"}

# Seeds to exclude: {(env_key, method): {seed_suffixes}}
EXCLUDE_SEEDS = {
    ("smac_MMM2", "MUTE(ours)"): {"seed_0", "seed_42"},
}

# Environments that use test_battle_won_mean (SMAC-based)
# Non-SMAC envs (hallway, tj) use different perf metrics — skip for now
ENVS = [
    "smac_MMM2", "smac_corridor", "smac_1o_10b_vs_1r", "smac_1o_2r_vs_4r",
    "zerg_10_vs_10", "protoss_5_vs_5", "terran_10_vs_10",
    "hallway", "hallway_group", "tj", "tj_hard",
]


def clean_prefix(prefix):
    parts = prefix.split("/")
    dirname = parts[1]
    for strip in ["extend_", "Place_"]:
        if dirname.startswith(strip):
            dirname = dirname[len(strip):]
    parts[1] = dirname
    # Remove stray "plot/" segment (e.g. ".../1150/plot/seed_" -> ".../1150/seed_")
    parts = [p for p in parts if p != "plot"]
    return "/".join(parts)


def ci95(vals):
    n = len(vals)
    mean = np.mean(vals)
    if n <= 1:
        return mean, 0.0
    se = stats.sem(vals)
    ci = se * stats.t.ppf(0.80, n - 1)
    return mean, ci


def extract_wandb_summary(filepath, metric_name):
    """Extract a metric value from wandb Run summary block at end of info.err."""
    if not os.path.exists(filepath):
        return None
    with open(filepath) as f:
        content = f.read()
    # Look for "wandb: <metric_name> <value>" in summary section
    pattern = rf'wandb:\s+{re.escape(metric_name)}\s+([\d.eE+-]+)'
    matches = re.findall(pattern, content)
    if matches:
        return float(matches[-1])
    return None


def extract_last_stat_line_metric(filepath, metric_name):
    """Extract the last occurrence of a metric from tab-separated stat lines."""
    if not os.path.exists(filepath):
        return None
    with open(filepath) as f:
        content = f.read()
    pattern = rf'{re.escape(metric_name)}:\s+([\d.eE+-]+)'
    matches = re.findall(pattern, content)
    if matches:
        return float(matches[-1])
    return None


def extract_ic3net_metrics(seed_dir):
    """Extract win rate (Success) and comm rate (Comm-Action mean) from IC3Net info.out."""
    out_path = os.path.join(seed_dir, "info.out")
    if not os.path.exists(out_path):
        return None, None
    with open(out_path) as f:
        content = f.read()

    # Last Success value
    success_matches = re.findall(r'Success:\s+([\d.]+)', content)
    win_rate = float(success_matches[-1]) if success_matches else None

    # Last Comm-Action array — average across agents
    comm_matches = re.findall(r'Comm-Action:\s+\[([^\]]+)\]', content)
    if comm_matches:
        vals = [float(x) for x in comm_matches[-1].split()]
        comm_rate = np.mean(vals)
    else:
        comm_rate = None

    return comm_rate, win_rate


def extract_metrics(method, seed_dir):
    """Return (comm_rate, win_rate) for a given method and seed directory."""
    err_path = os.path.join(seed_dir, "info.err")

    if method == "IC3Net":
        return extract_ic3net_metrics(seed_dir)

    # --- Win rate ---
    if method == "MAPPO":
        win_rate = extract_wandb_summary(err_path, "eval_win_rate")
        if win_rate is None:
            win_rate = extract_wandb_summary(err_path, "test_battle_won_mean")
        if win_rate is None:
            win_rate = extract_last_stat_line_metric(err_path, "test_battle_won_mean")
    elif method == "TarMAC":
        # TarMAC logs "success" in wandb summary (same as IC3Net convention)
        win_rate = extract_wandb_summary(err_path, "success")
    else:
        # Try wandb summary first, then fall back to last stat line
        win_rate = extract_wandb_summary(err_path, "test_battle_won_mean")
        if win_rate is None:
            win_rate = extract_last_stat_line_metric(err_path, "test_battle_won_mean")

    # --- Comm rate ---
    if method in NO_COMM_METHODS:
        comm_rate = 0.0
    elif method in ALWAYS_COMM_METHODS:
        comm_rate = 1.0
    elif method == "MUTE(ours)":
        comm_rate = extract_wandb_summary(err_path, "comm_l0_norm")
        if comm_rate is None:
            comm_rate = extract_last_stat_line_metric(err_path, "comm_l0_norm")
    elif method == "TarMAC":
        comm_rate = extract_wandb_summary(err_path, "comm_action_mean")
        if comm_rate is None:
            comm_rate = extract_last_stat_line_metric(err_path, "comm_action_mean")
    elif method == "MAIC":
        comm_rate = extract_wandb_summary(err_path, "comm_rate")
        if comm_rate is None:
            comm_rate = extract_last_stat_line_metric(err_path, "comm_rate")
    elif method == "SMS":
        comm_rate = extract_wandb_summary(err_path, "test_communication_rate_mean")
        if comm_rate is None:
            comm_rate = extract_last_stat_line_metric(err_path, "test_communication_rate_mean")
    else:
        comm_rate = None

    return comm_rate, win_rate


def plot_env(env_key, env_prefixes, output_dir="."):
    """Create a scatter plot for one environment."""
    method_data = {}

    for method, prefix in sorted(env_prefixes.items()):
        clean = clean_prefix(prefix)
        # Try override dir first, fall back to default jobs dir
        base = METHOD_DIR_OVERRIDE.get(method, JOBS_DIR)
        seed_dir_pattern = os.path.join(base, clean + "*")
        seed_dirs = sorted(glob.glob(seed_dir_pattern))
        if not seed_dirs and base != JOBS_DIR:
            seed_dirs = sorted(glob.glob(os.path.join(JOBS_DIR, clean + "*")))

        excluded = EXCLUDE_SEEDS.get((env_key, method), set())
        comm_rates = []
        win_rates = []
        for sd in seed_dirs:
            if os.path.basename(sd) in excluded:
                continue
            comm_rate, win_rate = extract_metrics(method, sd)
            if comm_rate is not None and win_rate is not None:
                comm_rates.append(comm_rate)
                win_rates.append(win_rate)

        if not win_rates:
            print(f"  {method}: no data found")
            continue

        cr_mean, cr_ci = ci95(comm_rates)
        wr_mean, wr_ci = ci95(win_rates)
        method_data[method] = (cr_mean, cr_ci, wr_mean, wr_ci, len(win_rates))
        print(f"  {method}: seeds={len(win_rates)}, comm={cr_mean:.4f}±{cr_ci:.4f}, win={wr_mean:.4f}±{wr_ci:.4f}")

    if not method_data:
        print(f"  No data for {env_key}, skipping plot.")
        return

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))

    markers = {'QMIX': 's', 'MASIA': 'D', 'MAPPO': '^', 'MUTE(ours)': '*',
               'IC3Net': 'o', 'TarMAC': 'v', 'MAIC': 'P', 'SMS': 'X'}
    colors = {'IC3Net': '#1F77B4', 'TarMAC': '#D62728', 'MAIC': '#9467BD',
              'QMIX': '#FF7F0E', 'MASIA': '#2CA02C', 'MAPPO': '#8C564B',
              'SMS': '#17BECF', 'MUTE(ours)': '#E377C2'}

    for method, (cr_mean, cr_ci, wr_mean, wr_ci, n_seeds) in method_data.items():
        marker = markers.get(method, 'o')
        color = colors.get(method, '#333333')
        ax.errorbar(cr_mean, wr_mean, xerr=cr_ci, yerr=wr_ci,
                     fmt=marker, color=color, markersize=10, capsize=4,
                     linewidth=1.5, markeredgewidth=1.5)
        # Separate scatter for legend (no error bars shown in legend)
        ax.scatter([], [], marker=marker, color=color, s=80, label=method)

    ax.set_xlabel("Communication Rate", fontsize=13)
    ax.set_ylabel("Test Win Rate", fontsize=13)
    ax.set_title(f"Communication Rate vs. Performance — {env_key}", fontsize=14)
    ax.legend(fontsize=10, loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1.05)

    out_path = os.path.join(output_dir, f"comm_vs_perf_{env_key}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    for env_key in ENVS:
        env_prefixes = data["ENV_PREFIXES"].get(env_key, {})
        if not env_prefixes:
            print(f"No prefixes for {env_key}, skipping.")
            continue
        print(f"\n{'='*60}")
        print(f"Environment: {env_key}")
        print(f"{'='*60}")
        plot_env(env_key, env_prefixes)
