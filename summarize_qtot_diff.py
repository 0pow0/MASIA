"""Summarize max-norm of (Q_tot_base - Q_tot_curr) per episode across all environments."""

import os
import torch
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "qtot_diff_logs")

# Friendly names for env/map paths
ENV_NAMES = {
    ("sc2", "MMM2"): "MMM2",
    ("sc2", "corridor"): "corridor",
    ("sc2", "1o_10b_vs_1r"): "1o_10b_vs_1r",
    ("sc2", "1o_2r_vs_4r"): "1o_2r_vs_4r",
    ("hallway", "hallway-4x6x8x10-4p"): "hallway",
    ("hallway_group", "hallway-3x5x7x4x6x8x10-0x0x0x1x1x1x1-7p"): "hallway_group",
    ("sc2v2", "10gen_zerg"): "zerg_10v10",
    ("sc2v2", "10gen_protoss"): "protoss_5v5",
    ("sc2v2", "10gen_terran"): "terran_10v10",
    ("traffic_junction", "traffic_junction-10p-14d-0v-medium"): "tj_medium",
    ("traffic_junction", "traffic_junction-20p-18d-0v-hard"): "tj_hard",
}


def find_pth_files(root):
    """Find all qtot_diff.pth files and extract env/map from path."""
    results = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f == "qtot_diff.pth":
                rel = os.path.relpath(dirpath, root)
                parts = rel.split(os.sep)
                # path structure: env/map/config_remark/
                if len(parts) >= 2:
                    env, map_name = parts[0], parts[1]
                    name = ENV_NAMES.get((env, map_name), f"{env}/{map_name}")
                    results.append((name, os.path.join(dirpath, f)))
    return sorted(results, key=lambda x: x[0])


def summarize_one(path):
    """Compute summary stats from a single qtot_diff.pth."""
    d = torch.load(path, map_location="cpu")
    diff = d["diff"]       # [bs, seq_len, 1]
    mask = d["mask"]       # [bs, seq_len, 1]
    if mask.dim() == 3 and diff.dim() == 3 and mask.shape[-1] != diff.shape[-1]:
        mask = mask[:, :, 0:1].expand_as(diff)
    elif mask.dim() == 3 and diff.dim() == 3:
        mask = mask.expand_as(diff)

    bs = diff.shape[0]
    if mask.sum().item() == 0:
        return None

    # Per-episode max norm: max |diff| across timesteps for each episode
    abs_diff = diff.abs()
    # Set masked-out positions to 0 so they don't affect max
    masked_abs = abs_diff * mask
    ep_max_norms = masked_abs.squeeze(-1).max(dim=1)[0].numpy()  # [bs]

    mean = np.mean(ep_max_norms)
    ci95 = 1.96 * np.std(ep_max_norms) / np.sqrt(len(ep_max_norms))
    min_val = np.min(ep_max_norms)
    max_val = np.max(ep_max_norms)
    median = np.median(ep_max_norms)
    q25 = np.percentile(ep_max_norms, 25)
    q75 = np.percentile(ep_max_norms, 75)

    q_base = d.get("q_base")
    n_agents = q_base.shape[-1] if q_base is not None else "?"

    return {
        "mean": mean,
        "ci95": ci95,
        "min": min_val,
        "max": max_val,
        "median": median,
        "q25": q25,
        "q75": q75,
        "n_agents": n_agents,
        "n_episodes": bs,
    }


def main():
    entries = find_pth_files(RESULTS_DIR)
    if not entries:
        print(f"No qtot_diff.pth files found under {RESULTS_DIR}")
        return

    # Header
    print(f"\n{'='*100}")
    print(f"  Max-Norm of (Q_tot_base - Q_tot_curr) per episode (across {len(entries)} environments)")
    print(f"{'='*100}")
    print(f"{'Env':<20} {'Mean':>10} {'CI95':>10} {'Min':>10} {'Max':>10} {'Median':>10} {'Q25':>10} {'Q75':>10} {'#Ep':>6}")
    print(f"{'-'*20} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*6}")

    all_stats = []
    for name, path in entries:
        stats = summarize_one(path)
        if stats is None:
            print(f"{name:<20} {'(no valid data)':>10}")
            continue
        all_stats.append((name, stats))
        print(
            f"{name:<20} "
            f"{stats['mean']:>10.4f} "
            f"{stats['ci95']:>10.4f} "
            f"{stats['min']:>10.4f} "
            f"{stats['max']:>10.4f} "
            f"{stats['median']:>10.4f} "
            f"{stats['q25']:>10.4f} "
            f"{stats['q75']:>10.4f} "
            f"{stats['n_episodes']:>6}"
        )

    if all_stats:
        print(f"{'-'*100}")
        means = [s["mean"] for _, s in all_stats]
        maxs = [s["max"] for _, s in all_stats]
        print(
            f"{'AVERAGE':<20} "
            f"{np.mean(means):>10.4f} "
            f"{'':>10} "
            f"{'':>10} "
            f"{np.mean(maxs):>10.4f}"
        )
    print()


if __name__ == "__main__":
    main()
