# Profile the computation cost (wall-clock time and FLOPs) of MVE label collection
# as a function of message dimensionality and sequence length.
#
# Uses a single environment and sweeps over configurable parameter ranges.
#
# Example:
#   python profile_mve_labels.py --config=masia --env-config=traffic_junction \
#       with profile_env_name=tj_medium n_profile_iters=20 \
#       sweep_msg_dims="[4,8,16,32,64]" \
#       sweep_seq_lens="[10,20,40,60]"
#
# Output: results/profile/sweep_<env_name>.json

import numpy as np
import os
import sys
import json
import time
import collections
from os.path import dirname, abspath
from copy import deepcopy
from types import SimpleNamespace as SN

import torch as th

# Add src/ to path
src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, src_path)

from sacred import Experiment, SETTINGS
from sacred.observers import FileStorageObserver
from sacred.utils import apply_backspaces_and_linefeeds
from utils.logging import get_logger, Logger

from modules.latent_models import REGISTRY as model_REGISTRY
from modules.state_encoders import REGISTRY as state_enc_REGISTRY
from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY
from controllers import REGISTRY as mac_REGISTRY
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot

SETTINGS['CAPTURE_MODE'] = "fd"
logger = get_logger()

ex = Experiment("profile_mve")
ex.logger = logger
ex.captured_out_filter = apply_backspaces_and_linefeeds


def _get_config(params, arg_name, subfolder):
    config_name = None
    for _i, _v in enumerate(params):
        if _v.split("=")[0] == arg_name:
            config_name = _v.split("=")[1]
            del params[_i]
            break
    if config_name is not None:
        with open(os.path.join(src_path, "config", subfolder, "{}.yaml".format(config_name)), "r") as f:
            import yaml
            try:
                config_dict = yaml.load(f)
            except yaml.YAMLError as exc:
                assert False, "{}.yaml error: {}".format(config_name, exc)
        return config_dict


def recursive_dict_update(d, u):
    for k, v in u.items():
        if isinstance(v, collections.Mapping):
            d[k] = recursive_dict_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def config_copy(config):
    if isinstance(config, dict):
        return {k: config_copy(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [config_copy(v) for v in config]
    else:
        return deepcopy(config)


def compute_stats(times):
    """Compute mean, std, and 95% CI from a list of times."""
    arr = np.array(times)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = 1.96 * std / np.sqrt(n) if n > 1 else 0.0
    return {
        "mean_s": mean,
        "std_s": std,
        "ci95_low": mean - ci95,
        "ci95_high": mean + ci95,
        "n": n,
    }


# ---------------------------------------------------------------------------
# MVE label collection steps (same as before)
# ---------------------------------------------------------------------------

def collect_mve_labels_step1(frozen_mac, batch, n_agents):
    """Step 1: Extract messages from all agents."""
    max_seq_length = batch.max_seq_length
    bs = batch.batch_size
    messages_list = []
    for t in range(max_seq_length - 1):
        messages_t = frozen_mac.get_messages(batch, t=t, silence_mask=None)
        messages_list.append(messages_t)
    messages = th.stack(messages_list, dim=1)
    return messages


def collect_mve_labels_step2(frozen_mac, frozen_mixer, batch, actions, n_agents):
    """Step 2: Compute Q_context (Q-values with all agents communicating)."""
    max_seq_length = batch.max_seq_length
    bs = batch.batch_size
    with th.no_grad():
        mac_out_context = []
        frozen_mac.init_hidden(bs)
        for t in range(max_seq_length - 1):
            state_repr_t = frozen_mac.enc_forward(batch, t=t, silence_mask=None)
            agent_outs = frozen_mac.rl_forward(batch, state_repr_t, t=t)
            mac_out_context.append(agent_outs)
        mac_out_context = th.stack(mac_out_context, dim=1)
        chosen_qvals_context = th.gather(mac_out_context, dim=3, index=actions).squeeze(3)
        if frozen_mixer is not None:
            q_context = frozen_mixer(chosen_qvals_context, batch["state"][:, :-1]).squeeze(-1)
        else:
            q_context = chosen_qvals_context.sum(dim=2)
    return q_context


def collect_mve_labels_step3(frozen_mac, frozen_mixer, batch, actions, q_context, n_agents):
    """Step 3: For each agent i, compute Q_neg_i and labels."""
    max_seq_length = batch.max_seq_length
    bs = batch.batch_size
    device = q_context.device
    labels = th.zeros(bs, max_seq_length - 1, n_agents, device=device)

    for i in range(n_agents):
        with th.no_grad():
            silence_mask = th.zeros(bs, n_agents, device=device)
            silence_mask[:, i] = 1.0

            mac_out_neg_i = []
            frozen_mac.init_hidden(bs)
            for t in range(max_seq_length - 1):
                state_repr_t = frozen_mac.enc_forward(batch, t=t, silence_mask=silence_mask)
                agent_outs = frozen_mac.rl_forward(batch, state_repr_t, t=t)
                mac_out_neg_i.append(agent_outs)

            mac_out_neg_i = th.stack(mac_out_neg_i, dim=1)
            chosen_qvals_neg_i = th.gather(mac_out_neg_i, dim=3, index=actions).squeeze(3)

            if frozen_mixer is not None:
                q_neg_i = frozen_mixer(chosen_qvals_neg_i, batch["state"][:, :-1]).squeeze(-1)
            else:
                q_neg_i = chosen_qvals_neg_i.sum(dim=2)

            labels[:, :, i] = (q_context - q_neg_i).detach()

    return labels


def collect_mve_labels_all(frozen_mac, frozen_mixer, batch, n_agents):
    """Full label collection (Steps 1-3 combined)."""
    actions = batch["actions"][:, :-1]
    messages = collect_mve_labels_step1(frozen_mac, batch, n_agents)
    q_context = collect_mve_labels_step2(frozen_mac, frozen_mixer, batch, actions, n_agents)
    labels = collect_mve_labels_step3(frozen_mac, frozen_mixer, batch, actions, q_context, n_agents)
    return labels, messages


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

def _time_fn(fn, n_warmup, n_iters, use_cuda=True):
    """Time a function with warmup, return per-iteration times."""
    for _ in range(n_warmup):
        fn()
    if use_cuda:
        th.cuda.synchronize()

    times = []
    for _ in range(n_iters):
        if use_cuda:
            th.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if use_cuda:
            th.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return times


def _measure_flops(fn, use_cuda=True):
    """Measure FLOPs for a single call using torch.profiler."""
    try:
        from torch.profiler import profile, ProfilerActivity
        activities = [ProfilerActivity.CPU]
        if use_cuda:
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities, record_shapes=True, with_flops=True) as prof:
            fn()
        events = prof.key_averages()
        return sum(e.flops for e in events if e.flops > 0)
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Build models for a given state_repre_dim
# ---------------------------------------------------------------------------

def _build_models(args, scheme, groups, env_info, _log):
    """Build MAC, latent model, learner, and trigger phase2 for profiling."""
    mac = mac_REGISTRY[args.mac](scheme, groups, args)
    latent_model = model_REGISTRY[args.latent_model](args)
    log = Logger(_log)
    learner = le_REGISTRY[args.learner](mac, latent_model, scheme, log, args)
    if args.use_cuda:
        learner.cuda()
    learner._transition_to_phase2(t_env=0)
    return learner, mac


# ---------------------------------------------------------------------------
# Sweep runners
# ---------------------------------------------------------------------------

def profile_full_pipeline(frozen_mac, frozen_mixer, batch, n_agents, n_warmup, n_iters, use_cuda):
    """Profile full MVE label collection and per-step breakdown."""
    actions = batch["actions"][:, :-1]

    total_times = _time_fn(
        lambda: collect_mve_labels_all(frozen_mac, frozen_mixer, batch, n_agents),
        n_warmup, n_iters, use_cuda,
    )
    step1_times = _time_fn(
        lambda: collect_mve_labels_step1(frozen_mac, batch, n_agents),
        n_warmup, n_iters, use_cuda,
    )
    # Need q_context for step3
    q_context = collect_mve_labels_step2(frozen_mac, frozen_mixer, batch, actions, n_agents)
    step2_times = _time_fn(
        lambda: collect_mve_labels_step2(frozen_mac, frozen_mixer, batch, actions, n_agents),
        n_warmup, n_iters, use_cuda,
    )
    step3_times = _time_fn(
        lambda: collect_mve_labels_step3(frozen_mac, frozen_mixer, batch, actions, q_context, n_agents),
        n_warmup, n_iters, use_cuda,
    )
    flops = _measure_flops(
        lambda: collect_mve_labels_all(frozen_mac, frozen_mixer, batch, n_agents),
        use_cuda,
    )

    return {
        "total": compute_stats(total_times),
        "step1_messages": compute_stats(step1_times),
        "step2_q_context": compute_stats(step2_times),
        "step3_q_neg_i": compute_stats(step3_times),
        "flops": flops,
        "gflops": flops / 1e9,
    }


# ---------------------------------------------------------------------------
# Main profiling entry point
# ---------------------------------------------------------------------------

def profile_sweep(args, _log):
    """Run sweeps over message dimensionality and sequence length."""
    log = Logger(_log)
    use_cuda = args.use_cuda

    # Parse sweep parameters (defaults if not specified)
    sweep_msg_dims = getattr(args, 'sweep_msg_dims', [4, 8, 16, 32])
    sweep_seq_lens = getattr(args, 'sweep_seq_lens', [10, 20, 40, 60])
    if isinstance(sweep_msg_dims, str):
        sweep_msg_dims = eval(sweep_msg_dims)
    if isinstance(sweep_seq_lens, str):
        sweep_seq_lens = eval(sweep_seq_lens)

    n_iters = getattr(args, 'n_profile_iters', 20)
    n_warmup = getattr(args, 'n_warmup_iters', 3)
    base_msg_dim = args.state_repre_dim  # original from config
    base_batch_size = args.batch_size

    # ----- 1. Init env and collect episodes once -----
    runner = r_REGISTRY[args.runner](args=args, logger=log)
    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    if "unit_dim" in env_info:
        args.unit_dim = env_info["unit_dim"]

    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}

    # Collect enough episodes for the batch size
    n_episodes_needed = base_batch_size + 5
    buffer = ReplayBuffer(
        scheme, groups, max(args.buffer_size, n_episodes_needed + 10),
        env_info["episode_limit"] + 1,
        preprocess=preprocess,
        device="cpu" if args.buffer_cpu_only else args.device,
    )

    # Need a MAC to run episodes (use base config)
    args.state_repre_dim = base_msg_dim
    args.batch_size = base_batch_size
    mac_for_runner = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
    if use_cuda:
        mac_for_runner.cuda()
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac_for_runner)

    _log.info(f"Collecting {n_episodes_needed} episodes...")
    for i in range(n_episodes_needed):
        episode_batch = runner.run(test_mode=False)
        buffer.insert_episode_batch(episode_batch)
        if (i + 1) % 10 == 0:
            _log.info(f"  Collected {i + 1}/{n_episodes_needed} episodes")

    runner.close_env()

    _log.info(f"Env info: n_agents={args.n_agents}, n_actions={args.n_actions}, "
              f"obs_shape={env_info['obs_shape']}, state_shape={args.state_shape}, "
              f"episode_limit={env_info['episode_limit']}")

    all_results = {
        "env_name": getattr(args, 'profile_env_name', 'unknown'),
        "env_info": {
            "n_agents": args.n_agents,
            "n_actions": args.n_actions,
            "obs_shape": int(env_info["obs_shape"]),
            "state_shape": int(np.prod(args.state_shape)) if isinstance(args.state_shape, (list, tuple)) else int(args.state_shape),
            "episode_limit": int(env_info["episode_limit"]),
        },
        "sweep_params": {
            "msg_dims": sweep_msg_dims,
            "seq_lens": sweep_seq_lens,
            "n_iters": n_iters,
            "n_warmup": n_warmup,
        },
    }

    # ----- 2. Sweep: message dimensionality (rebuild models for each) -----
    _log.info(f"\n{'='*60}")
    _log.info("SWEEP 1: Message dimensionality (state_repre_dim)")
    _log.info(f"{'='*60}")
    msg_dim_results = []
    for msg_dim in sweep_msg_dims:
        _log.info(f"\n--- msg_dim={msg_dim} ---")
        sweep_args = deepcopy(args)
        sweep_args.state_repre_dim = msg_dim
        sweep_args.batch_size = base_batch_size

        learner, mac = _build_models(sweep_args, buffer.scheme, groups, env_info, _log)
        frozen_mac = learner.frozen_mac
        frozen_mixer = learner.frozen_mixer

        # Sample batch with base batch_size
        episode_sample = buffer.sample(base_batch_size)
        max_ep_t = episode_sample.max_t_filled()
        episode_sample = episode_sample[:, :max_ep_t]
        if episode_sample.device != args.device:
            episode_sample.to(args.device)

        res = profile_full_pipeline(
            frozen_mac, frozen_mixer, episode_sample,
            args.n_agents, n_warmup, n_iters, use_cuda,
        )
        res["msg_dim"] = msg_dim
        res["batch_size"] = base_batch_size
        res["seq_length"] = int(episode_sample.max_seq_length)
        msg_dim_results.append(res)

        _log.info(f"  total: {res['total']['mean_s']:.4f}s +/- {res['total']['std_s']:.4f}s  "
                  f"| step3: {res['step3_q_neg_i']['mean_s']:.4f}s  | {res['gflops']:.2f} GFLOPs")

        del learner, mac, frozen_mac, frozen_mixer
        if use_cuda:
            th.cuda.empty_cache()

    all_results["sweep_msg_dim"] = msg_dim_results

    # ----- 3. Sweep: sequence length (truncate episodes) -----
    _log.info(f"\n{'='*60}")
    _log.info("SWEEP 2: Sequence length (truncated episodes)")
    _log.info(f"{'='*60}")
    seq_len_results = []

    args.state_repre_dim = base_msg_dim
    args.batch_size = base_batch_size
    learner, mac = _build_models(args, buffer.scheme, groups, env_info, _log)
    frozen_mac = learner.frozen_mac
    frozen_mixer = learner.frozen_mixer

    # Sample a full batch once
    episode_sample_full = buffer.sample(base_batch_size)
    max_ep_t = episode_sample_full.max_t_filled()
    episode_sample_full = episode_sample_full[:, :max_ep_t]
    if episode_sample_full.device != args.device:
        episode_sample_full.to(args.device)

    actual_max_seq = int(episode_sample_full.max_seq_length)
    _log.info(f"  Full batch max_seq_length={actual_max_seq}")

    for seq_len in sweep_seq_lens:
        # Truncate to seq_len + 1 timesteps (need +1 for next-step targets)
        trunc = min(seq_len + 1, actual_max_seq)
        if trunc <= 2:
            _log.warning(f"  Skipping seq_len={seq_len}: too short after truncation")
            continue

        _log.info(f"\n--- seq_len={seq_len} (truncated to {trunc} timesteps) ---")
        episode_sample = episode_sample_full[:, :trunc]

        res = profile_full_pipeline(
            frozen_mac, frozen_mixer, episode_sample,
            args.n_agents, n_warmup, n_iters, use_cuda,
        )
        res["msg_dim"] = base_msg_dim
        res["batch_size"] = base_batch_size
        res["seq_length"] = trunc
        seq_len_results.append(res)

        _log.info(f"  total: {res['total']['mean_s']:.4f}s +/- {res['total']['std_s']:.4f}s  "
                  f"| step3: {res['step3_q_neg_i']['mean_s']:.4f}s  | {res['gflops']:.2f} GFLOPs")

    del learner, mac, frozen_mac, frozen_mixer
    if use_cuda:
        th.cuda.empty_cache()

    all_results["sweep_seq_len"] = seq_len_results

    # ----- Save results -----
    env_name = getattr(args, 'profile_env_name', 'unknown')
    output_dir = getattr(args, 'profile_output_dir', 'results/profile')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"sweep_{env_name}.json")

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # ----- Print summary table -----
    _log.info(f"\n{'='*60}")
    _log.info(f"SUMMARY: {env_name}  (n_agents={args.n_agents})")
    _log.info(f"{'='*60}")

    _log.info("\n-- Message dim sweep (fixed bs={}, seq_len=auto) --".format(base_batch_size))
    _log.info(f"  {'msg_dim':>8s}  {'total(s)':>10s}  {'step3(s)':>10s}  {'GFLOPs':>8s}")
    for r in msg_dim_results:
        _log.info(f"  {r['msg_dim']:8d}  {r['total']['mean_s']:10.4f}  "
                  f"{r['step3_q_neg_i']['mean_s']:10.4f}  {r['gflops']:8.2f}")

    _log.info(f"\n-- Seq length sweep (fixed msg_dim={base_msg_dim}, bs={base_batch_size}) --")
    _log.info(f"  {'seq_len':>8s}  {'total(s)':>10s}  {'step3(s)':>10s}  {'GFLOPs':>8s}")
    for r in seq_len_results:
        _log.info(f"  {r['seq_length']:8d}  {r['total']['mean_s']:10.4f}  "
                  f"{r['step3_q_neg_i']['mean_s']:10.4f}  {r['gflops']:8.2f}")

    _log.info(f"\nSaved to: {output_path}")


@ex.main
def my_main(_run, _config, _log):
    config = config_copy(_config)
    np.random.seed(config.get("seed", 42))
    th.manual_seed(config.get("seed", 42))
    config['env_args']['seed'] = config.get("seed", 42)

    args = SN(**config)
    args.device = "cuda" if args.use_cuda else "cpu"

    profile_sweep(args, _log)


if __name__ == '__main__':
    import yaml

    params = deepcopy(sys.argv)
    th.set_num_threads(1)

    # Load default config
    with open(os.path.join(src_path, "config", "default.yaml"), "r") as f:
        config_dict = yaml.load(f)

    # Load algorithm and env configs
    env_config = _get_config(params, "--env-config", "envs")
    alg_config = _get_config(params, "--config", "algs")
    config_dict = recursive_dict_update(config_dict, env_config)
    config_dict = recursive_dict_update(config_dict, alg_config)

    # Profiling defaults (overridable via Sacred 'with')
    config_dict.setdefault("n_profile_iters", 20)
    config_dict.setdefault("n_warmup_iters", 3)
    config_dict.setdefault("profile_output_dir", "results/profile")
    config_dict.setdefault("profile_env_name", "unknown")
    config_dict.setdefault("sweep_msg_dims", [4, 8, 16, 32])
    config_dict.setdefault("sweep_seq_lens", [10, 20, 40, 60])

    # Disable unnecessary features for profiling
    config_dict["use_tensorboard"] = False
    config_dict["use_wandb"] = False
    config_dict["save_model"] = False

    # Parse --key=value style args
    def _get_argv_config(params):
        config = {}
        to_del = []
        for _i, _v in enumerate(params):
            item = _v.split("=")[0]
            if item[:2] == "--" and item not in ["envs", "algs"]:
                config_v = _v.split("=")[1]
                try:
                    config_v = eval(config_v)
                except:
                    pass
                config[item[2:]] = config_v
                to_del.append(_v)
        for _v in to_del:
            params.remove(_v)
        return config

    config_dict = recursive_dict_update(config_dict, _get_argv_config(params))

    ex.add_config(config_dict)

    # Minimal sacred observer
    results_path = os.path.join(dirname(abspath(__file__)), "results")
    file_obs_path = os.path.join(results_path, "sacred/profile")
    ex.observers.append(FileStorageObserver.create(file_obs_path))

    ex.run_commandline(params)
