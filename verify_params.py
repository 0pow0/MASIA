"""Verify model parameter counts and inference latency for QMIX, MAPPO and MASIA on 1o_10b_vs_1r."""
import sys
sys.path.insert(0, "src")

import torch as th
from types import SimpleNamespace
from modules.agents.rnn_agent import RNNAgent
from modules.agents.masia_agent import MASIAAgent
from modules.mixers.qmix import QMixer
from modules.latent_models.mlp import TransitionModel
from modules.critics.centralV import CentralVCritic


def count_params(model, only_trainable=False):
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def params_to_mb(n, bytes_per_param=4):
    return n * bytes_per_param / (1024 * 1024)


def print_named_params(model, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    total = 0
    for name, p in model.named_parameters():
        print(f"  {name:45s} {str(list(p.shape)):20s} {p.numel():>8,}  {'(frozen)' if not p.requires_grad else ''}")
        total += p.numel()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    print(f"  {'':45s} {'Total':>20s} {total:>8,}")
    print(f"  {'':45s} {'Trainable':>20s} {trainable:>8,}")
    if frozen > 0:
        print(f"  {'':45s} {'Frozen':>20s} {frozen:>8,}")


# ── Map: 1o_10b_vs_1r ──
# n_agents=11, n_enemies=1, unit_type_bits=2, race=Z/Z
# obs_size=84, state_size=148, n_actions=7, input_shape=95

common = dict(
    n_agents=11,
    n_actions=7,
    state_shape=(148,),
    obs_agent_id=True,
    obs_last_action=False,
    use_rnn=True,
    hidden_dim=64,
    mixing_embed_dim=32,
    hypernet_layers=2,
    hypernet_embed=64,
)

obs_size = 84
input_shape = obs_size + 11  # obs + agent_id = 95

# ════════════════════════════════════════════
#  QMIX
# ════════════════════════════════════════════
qmix_args = SimpleNamespace(**common)

rnn_agent = RNNAgent(input_shape, qmix_args)
qmix_mixer = QMixer(qmix_args)

print_named_params(rnn_agent, "QMIX: RNN Agent")
print_named_params(qmix_mixer, "QMIX: Mixer")

qmix_total = count_params(rnn_agent) + count_params(qmix_mixer)
print(f"\n>>> QMIX total (agent + mixer): {qmix_total:,}  ({params_to_mb(qmix_total):.2f} MB)")

# ════════════════════════════════════════════
#  MAPPO
# ════════════════════════════════════════════
mappo_common = dict(
    n_agents=11,
    n_actions=7,
    state_shape=(148,),
    obs_agent_id=True,
    obs_last_action=False,
    obs_individual_obs=False,
    use_rnn=False,
    hidden_dim=64,
)

mappo_args = SimpleNamespace(**mappo_common)

mappo_actor = RNNAgent(input_shape, mappo_args)

# CentralVCritic needs a scheme dict; build it manually
critic_scheme = {
    "state": {"vshape": 148},
    "obs": {"vshape": obs_size},
    "actions_onehot": {"vshape": (common["n_actions"],)},
}
mappo_critic = CentralVCritic(critic_scheme, mappo_args)

print_named_params(mappo_actor, "MAPPO: Actor (RNNAgent, use_rnn=False)")
print_named_params(mappo_critic, "MAPPO: Critic (CentralVCritic)")

mappo_total = count_params(mappo_actor) + count_params(mappo_critic)
print(f"\n>>> MAPPO total (actor + critic): {mappo_total:,}  ({params_to_mb(mappo_total):.2f} MB)")

# ════════════════════════════════════════════
#  MASIA
# ════════════════════════════════════════════
masia_extra = dict(
    env="sc2",
    state_encoder="ob_attn_ae",
    encoder_use_rnn=True,
    encoder_hidden_dim=32,
    ae_enc_hidden_dims=[],
    ae_dec_hidden_dims=[],
    attn_embed_dim=16,
    state_repre_dim=8,
    action_embed_dim=8,
    ob_embed_dim=32,
    concat_obs=True,
    use_latent_model=True,
    use_rew_pred=True,
    use_momentum_encoder=True,
    use_residual=True,
    spr_dim=32,
    model_hidden_dim=64,
    noise_env=False,
    noise_type=0,
    message_dropout_rate=0.3,
    eval_message_dropout_rate=0.0,
    momentum_tau=1,
)

masia_args = SimpleNamespace(**common, **masia_extra)

masia_agent = MASIAAgent(input_shape, masia_args)
masia_mixer = QMixer(masia_args)
latent_model = TransitionModel(masia_args)

print_named_params(masia_agent, "MASIA: Agent (incl. encoder, projection, target)")
print_named_params(masia_mixer, "MASIA: Mixer")
print_named_params(latent_model, "MASIA: Latent Model (TransitionModel)")

masia_agent_trainable = count_params(masia_agent, only_trainable=True)
masia_agent_all = count_params(masia_agent)
masia_mixer_total = count_params(masia_mixer)
latent_total = count_params(latent_model)

masia_trainable = masia_agent_trainable + masia_mixer_total + latent_total
masia_all = masia_agent_all + masia_mixer_total + latent_total
masia_frozen = masia_all - masia_trainable

print(f"\n>>> MASIA agent (all):       {masia_agent_all:>10,}  ({params_to_mb(masia_agent_all):.2f} MB)")
print(f">>> MASIA agent (trainable): {masia_agent_trainable:>10,}  ({params_to_mb(masia_agent_trainable):.2f} MB)")
print(f">>> MASIA mixer:             {masia_mixer_total:>10,}  ({params_to_mb(masia_mixer_total):.2f} MB)")
print(f">>> MASIA latent model:      {latent_total:>10,}  ({params_to_mb(latent_total):.2f} MB)")
print(f">>> MASIA total (trainable): {masia_trainable:>10,}  ({params_to_mb(masia_trainable):.2f} MB)")
print(f">>> MASIA total (all):       {masia_all:>10,}  ({params_to_mb(masia_all):.2f} MB)")
print(f">>> MASIA frozen:            {masia_frozen:>10,}  ({params_to_mb(masia_frozen):.2f} MB)")

# ════════════════════════════════════════════
#  Comparison
# ════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"  COMPARISON (count / MB)")
print(f"{'='*60}")
print(f"  QMIX  trainable:  {qmix_total:>10,}  ({params_to_mb(qmix_total):.2f} MB)")
print(f"  MAPPO trainable:  {mappo_total:>10,}  ({params_to_mb(mappo_total):.2f} MB)")
print(f"  MASIA trainable:  {masia_trainable:>10,}  ({params_to_mb(masia_trainable):.2f} MB)")
print(f"  MASIA all:        {masia_all:>10,}  ({params_to_mb(masia_all):.2f} MB)")
print(f"  MAPPO / QMIX:     {mappo_total / qmix_total:.2f}×")
print(f"  MASIA / QMIX:     {masia_trainable / qmix_total:.2f}×")

# ════════════════════════════════════════════
#  Inference FLOPs (one forward pass)
# ════════════════════════════════════════════

from torch.profiler import profile, ProfilerActivity

n_agents = common["n_agents"]
n_actions = common["n_actions"]
state_size = 148

device = th.device("cpu")  # profiler FLOPs counting works on CPU

# Put models in eval mode
rnn_agent.to(device).eval()
qmix_mixer.to(device).eval()
mappo_actor.to(device).eval()
mappo_critic.to(device).eval()
masia_agent.to(device).eval()
masia_mixer.to(device).eval()

# Prepare dummy inputs (batch_size=1, single-step inference)
bs = 1
qmix_inputs = th.randn(bs * n_agents, input_shape, device=device)
qmix_h = rnn_agent.init_hidden().expand(bs, n_agents, -1).contiguous().to(device)
qmix_state = th.randn(bs, 1, state_size, device=device)

mappo_inputs = th.randn(bs * n_agents, input_shape, device=device)
mappo_h = mappo_actor.init_hidden().expand(bs, n_agents, -1).contiguous().to(device)
# Critic input: state (148) + agent_id (11) = 159
mappo_critic_input = th.randn(bs, 1, n_agents, 148 + n_agents, device=device)

masia_inputs = th.randn(bs * n_agents, input_shape, device=device)
masia_h = masia_agent.init_hidden().expand(bs, n_agents, -1).contiguous().to(device)
masia_enc_h = masia_agent.encoder_init_hidden().expand(bs, n_agents, -1).contiguous().to(device)
masia_state = th.randn(bs, 1, state_size, device=device)


def measure_flops(forward_fn):
    """Run one forward pass under the profiler and return total FLOPs."""
    # Warm up once so lazy inits are done
    with th.no_grad():
        forward_fn()
    with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
        with th.no_grad():
            forward_fn()
    total_flops = sum(e.flops for e in prof.key_averages() if e.flops)
    return total_flops


def qmix_inference():
    q, _ = rnn_agent(qmix_inputs, qmix_h)
    q_chosen = q.view(bs, n_agents, n_actions).max(dim=-1)[0].unsqueeze(1)
    qmix_mixer(q_chosen, qmix_state)


def mappo_inference():
    pi, _ = mappo_actor(mappo_inputs, mappo_h)
    # Critic forward (bypass _build_inputs by calling layers directly)
    x = th.relu(mappo_critic.fc1(mappo_critic_input))
    x = th.relu(mappo_critic.fc2(x))
    mappo_critic.fc3(x)


def masia_inference():
    q, _, _ = masia_agent(masia_inputs, masia_h, masia_enc_h)
    q_chosen = q.view(bs, n_agents, n_actions).max(dim=-1)[0].unsqueeze(1)
    masia_mixer(q_chosen, masia_state)


print(f"\n{'='*60}")
print(f"  INFERENCE FLOPs (one forward pass, bs={bs})")
print(f"{'='*60}")

flops_results = {}
for name, fn in [("QMIX", qmix_inference), ("MAPPO", mappo_inference), ("MASIA", masia_inference)]:
    flops = measure_flops(fn)
    flops_results[name] = flops
    if flops >= 1e9:
        print(f"  {name:20s}  {flops/1e9:10.4f} GFLOPs")
    elif flops >= 1e6:
        print(f"  {name:20s}  {flops/1e6:10.4f} MFLOPs")
    else:
        print(f"  {name:20s}  {flops/1e3:10.4f} KFLOPs")

qmix_flops = flops_results["QMIX"]
print(f"\n  Relative to QMIX:")
for name, flops in flops_results.items():
    print(f"  {name:20s}  {flops / qmix_flops:.2f}×")
