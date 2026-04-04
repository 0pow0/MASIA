import json
import re
import os
import glob
import numpy as np
from scipy import stats

with open("/home/rzuo02/work/MASIA/icml_wandb_prefix.json") as f:
    data = json.load(f)

jobs_dir = "/home/rzuo02/work/MASIA/jobs"

# Override base directory per method if needed.
# E.g. METHOD_DIR_OVERRIDE = {"IC3Net": "/some/other/jobs/dir"}
METHOD_DIR_OVERRIDE = {
    "IC3Net": "/home/rzuo02/work/IC3Net/jobs",
    "TarMAC": "/home/rzuo02/work/tarmac/jobs",
    "MAIC": "/home/rzuo02/work/MAIC/jobs",
    "SMS": "/home/rzuo02/work/SMS/jobs",
}

ENV_KEY = "smac_1o_10b_vs_1r"


def clean_prefix(prefix):
    """Strip 'extend_' and 'Place_' from the directory name in the prefix."""
    parts = prefix.split("/")
    dirname = parts[1]
    for strip in ["extend_", "Place_"]:
        if dirname.startswith(strip):
            dirname = dirname[len(strip):]
    parts[1] = dirname
    return "/".join(parts)


def parse_time_passed(s):
    """Parse a 'Time passed: ...' string into total seconds."""
    total = 0
    m = re.search(r'(\d+)\s+hours?', s)
    if m:
        total += int(m.group(1)) * 3600
    m = re.search(r'(\d+)\s+minutes?', s)
    if m:
        total += int(m.group(1)) * 60
    m = re.search(r'(\d+)\s+seconds?', s)
    if m:
        total += int(m.group(1))
    return total


def extract_training_time(seed_dir):
    """Extract total training time in seconds from a seed directory.

    Tries two formats:
    1. info.err: "Time passed: X hours, Y minutes, Z seconds" (EPyMARL) — uses last occurrence
    2. info.out: "Time Xs" per epoch (IC3Net-style) — sums all epoch times
    Returns total seconds or None if not found.
    """
    # Format 1: EPyMARL cumulative time in info.err
    err_path = os.path.join(seed_dir, "info.err")
    if os.path.exists(err_path):
        with open(err_path) as f:
            content = f.read()
        matches = re.findall(r'Time passed:\s*(.+)', content)
        if matches:
            return parse_time_passed(matches[-1])

    # Format 2: IC3Net per-epoch time in info.out
    out_path = os.path.join(seed_dir, "info.out")
    if os.path.exists(out_path):
        with open(out_path) as f:
            content = f.read()
        epoch_times = re.findall(r'Epoch\s+\d+\t.*?\tTime\s+([\d.]+)s', content)
        if epoch_times:
            return sum(float(t) for t in epoch_times)

    return None


def seconds_to_hrs(s):
    """Convert seconds to hours as a decimal."""
    return f"{s / 3600:.2f}h"


def ci95(vals):
    n = len(vals)
    mean = np.mean(vals)
    if n <= 1:
        return mean, 0.0
    se = stats.sem(vals)
    ci = se * stats.t.ppf(0.975, n - 1)
    return mean, ci


env_prefixes = data["ENV_PREFIXES"].get(ENV_KEY, {})
if not env_prefixes:
    print(f"No prefixes found for {ENV_KEY}")
    exit(1)

print(f"Training wall-clock time for: {ENV_KEY}")
print("=" * 90)
print(f"{'Method':<15} {'Seeds':>5} {'Mean Time':>15} {'95% CI':>15} {'Min':>15} {'Max':>15}   Per-seed (seconds)")
print("=" * 90)

for method, prefix in sorted(env_prefixes.items()):
    base = METHOD_DIR_OVERRIDE.get(method, jobs_dir)
    clean = clean_prefix(prefix)
    seed_dir_pattern = os.path.join(base, clean + "*")
    seed_dirs = sorted(glob.glob(seed_dir_pattern))

    times = []
    seed_details = []
    for sd in seed_dirs:
        seed_name = os.path.basename(sd)
        secs = extract_training_time(sd)
        if secs is None:
            seed_details.append(f"{seed_name}=N/A")
            continue
        times.append(secs)
        seed_details.append(f"{seed_name}={secs:.0f}")

    if not times:
        print(f"{method:<15} {'0':>5} {'N/A':>15} {'N/A':>15} {'N/A':>15} {'N/A':>15}   (no logs found)")
        continue

    mean, ci = ci95(times)
    min_t = seconds_to_hrs(min(times))
    max_t = seconds_to_hrs(max(times))
    print(f"{method:<15} {len(times):>5} {seconds_to_hrs(mean):>15} {'+/- ' + seconds_to_hrs(ci):>15} {min_t:>15} {max_t:>15}   {seed_details}")
