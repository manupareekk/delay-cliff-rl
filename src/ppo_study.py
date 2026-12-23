"""
The Delay Cliff in Continuous Control RL:
Phase-Margin Collapse and Phase-Compensated Neural Smith Prediction (PC-NSP).

Pure JAX + Flax + Optax + Brax GPU-vectorized RL study.
Supports:
  - 6 robotics benchmarks: ant, halfcheetah, hopper, walker2d, humanoid, pusher
  - 6 methods: ppo, delay_dr, ab_ppo, caps_ppo, nsp_ppo, pc_nsp (+ pc_nsp_1step ablation)
  - Multi-seed training with running observation normalization & GAE-PPO
  - Comprehensive zero-shot evaluation:
      * Delays Δ ∈ {0, 1, 2, 3, 4, 5} (in-distribution & OOD)
      * Stochastic jittery delay Δ_t ∈ {Δ-1, Δ, Δ+1}
      * Compound sim-to-real shifts: gravity/mass scaling (0.75x, 1.25x), obs noise (σ=0.05)
      * Mechanistic diagnostics: Action FFT high-freq energy ratio, temporal jerk,
        empirical local policy Lipschitz L_π, and Δ-step predictor MSE.
"""

import argparse
import json
import os
import time
from typing import Any, Dict, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax import envs
import brax.io.mjcf as _brax_mjcf

# MuJoCo 3.3+ removed MjModel.geom_solmix which brax.io.mjcf.validate_model checks.
_brax_mjcf.validate_model = lambda *args, **kwargs: None


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    act_dim: int
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        # Actor
        a = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)))(x)
        a = nn.silu(a)
        a = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)))(a)
        a = nn.silu(a)
        mean = nn.Dense(self.act_dim, kernel_init=nn.initializers.orthogonal(0.01))(a)
        mean = jnp.tanh(mean)
        log_std = self.param("log_std", nn.initializers.constant(-0.5), (self.act_dim,))
        log_std = jnp.clip(log_std, -3.0, 0.5)

        # Critic
        v = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)))(x)
        v = nn.silu(v)
        v = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)))(v)
        v = nn.silu(v)
        val = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(v).squeeze(-1)
        return mean, log_std, val


class ResidualDynamicsPredictor(nn.Module):
    obs_dim: int
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, obs: jnp.ndarray, act: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([obs, act], axis=-1)
        h = nn.Dense(self.hidden_dim)(x)
        h = nn.LayerNorm()(h)
        h = nn.silu(h)
        h = nn.Dense(self.hidden_dim)(h)
        h = nn.LayerNorm()(h)
        h = nn.silu(h)
        delta = nn.Dense(self.obs_dim, kernel_init=nn.initializers.orthogonal(0.01))(h)
        return obs + delta


# ---------------------------------------------------------------------------
# Running Observation Normalization (Welford)
# ---------------------------------------------------------------------------

def init_norm_stats(obs_dim: int) -> Dict[str, jnp.ndarray]:
    return {
        "mean": jnp.zeros((obs_dim,), dtype=jnp.float32),
        "var": jnp.ones((obs_dim,), dtype=jnp.float32),
        "count": jnp.array(1e-4, dtype=jnp.float32),
    }


def update_norm_stats(stats: Dict[str, jnp.ndarray], batch_obs: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    # batch_obs: (..., obs_dim)
    flat = batch_obs.reshape(-1, batch_obs.shape[-1])
    b_mean = jnp.mean(flat, axis=0)
    b_var = jnp.var(flat, axis=0)
    b_count = jnp.array(flat.shape[0], dtype=jnp.float32)

    delta = b_mean - stats["mean"]
    tot_count = stats["count"] + b_count
    new_mean = stats["mean"] + delta * (b_count / tot_count)
    m_a = stats["var"] * stats["count"]
    m_b = b_var * b_count
    m2 = m_a + m_b + jnp.square(delta) * stats["count"] * b_count / tot_count
    new_var = m2 / tot_count
    return {"mean": new_mean, "var": jnp.maximum(new_var, 1e-6), "count": tot_count}


def normalize_obs(stats: Dict[str, jnp.ndarray], obs: jnp.ndarray) -> jnp.ndarray:
    return jnp.clip((obs - stats["mean"]) / jnp.sqrt(stats["var"] + 1e-6), -5.0, 5.0)


# ---------------------------------------------------------------------------
# Gaussian log-prob & entropy
# ---------------------------------------------------------------------------

def gaussian_log_prob(mean: jnp.ndarray, log_std: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
    std = jnp.exp(log_std)
    var = std * std
    log_p = -0.5 * (jnp.square(action - mean) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
    return jnp.sum(log_p, axis=-1)


def gaussian_entropy(log_std: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1)


# ---------------------------------------------------------------------------
# Environment Helpers (with optional physics scaling)
# ---------------------------------------------------------------------------

ENV_CONFIGS = {
    "ant":          {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "caps_t": 0.15, "caps_s": 0.10, "backend": "spring"},
    "halfcheetah":  {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "caps_t": 0.15, "caps_s": 0.10, "backend": "spring"},
    "hopper":       {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "caps_t": 0.15, "caps_s": 0.10, "backend": "spring"},
    "walker2d":     {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "caps_t": 0.15, "caps_s": 0.10, "backend": "spring"},
    "humanoid":     {"steps": 20_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "caps_t": 0.15, "caps_s": 0.10, "backend": "spring"},
    "pusher":       {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "caps_t": 0.15, "caps_s": 0.10, "backend": "generalized"},
}


def make_env(env_name: str, batch_size: int, episode_length: int = 1000,
             backend: str = "spring", gravity_scale: float = 1.0):
    last_err = None
    env = None
    for b in [backend, "spring", "positional", "generalized"]:
        try:
            env = envs.create(
                env_name=env_name,
                batch_size=batch_size,
                episode_length=episode_length,
                auto_reset=True,
                backend=b,
            )
            break
        except Exception as e:
            last_err = e
    if env is None:
        raise RuntimeError(f"Failed to create env {env_name}: {last_err}")

    if gravity_scale != 1.0:
        try:
            sys_obj = env.unwrapped.sys
            if hasattr(sys_obj, "gravity"):
                new_sys = sys_obj.replace(gravity=sys_obj.gravity * gravity_scale)
                env.unwrapped.sys = new_sys
            elif hasattr(sys_obj, "opt") and hasattr(sys_obj.opt, "gravity"):
                new_opt = sys_obj.opt.replace(gravity=sys_obj.opt.gravity * gravity_scale)
                env.unwrapped.sys = sys_obj.replace(opt=new_opt)
        except Exception as e:
            print(f"[warn] gravity_scale={gravity_scale} skipped for {env_name}: {e}", flush=True)
    return env


# ---------------------------------------------------------------------------
# Predictor Rollout Helper (Smith Predictor)
# ---------------------------------------------------------------------------

def smith_predict_state(
    pred_model: ResidualDynamicsPredictor,
    pred_params: Any,
    norm_delayed_obs: jnp.ndarray,
    act_buf: jnp.ndarray,
    delay: Any,
) -> jnp.ndarray:
    """
    Roll normalized delayed state s_{t-Δ} forward Δ steps through in-flight actions.
    Works with both static Python int and dynamic traced JAX int `delay`.
    """
    max_d = act_buf.shape[1]

    def body_fn(i, s):
        a = act_buf[:, max_d - delay + i, :]
        return jnp.clip(pred_model.apply(pred_params, s, a), -5.0, 5.0)

    return jax.lax.fori_loop(0, delay, body_fn, norm_delayed_obs)


# ---------------------------------------------------------------------------
# Training Loop (PPO + Delay-DR + AB-PPO + CAPS + Online Multi-Step Predictor)
# ---------------------------------------------------------------------------

def train_method(
    env_name: str,
    method: str,
    seed: int,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Methods:
      - ppo:          Nominal PPO (Δ_train=0)
      - delay_dr:     Memoryless PPO with Δ_train ~ Unif{0,1,2}
      - ab_ppo:       Action-Buffer PPO with [s_{t-Δ}, a_{t-2}, a_{t-1}, one_hot(Δ)] (Δ_train ∈ {0,1,2})
      - caps_ppo:     Nominal PPO + CAPS temporal & spatial smoothness regularization
      - nsp_ppo:      Nominal PPO + Online multi-step (K=4) Neural Smith Predictor (ablation w/o smoothness)
      - pc_nsp:       CAPS-PPO + Online multi-step (K=4) Neural Smith Predictor (Ours)
      - pc_nsp_1step: CAPS-PPO + Online 1-step Neural Smith Predictor (Ablation)
    """
    t_start = time.time()
    num_envs = cfg["num_envs"]
    unroll_len = cfg["unroll"]
    total_steps = cfg["steps"]
    num_updates = total_steps // (num_envs * unroll_len)
    backend = cfg["backend"]

    env = make_env(env_name, batch_size=num_envs, backend=backend)
    obs_dim = env.observation_size
    act_dim = env.action_size

    use_delay_train = method in ("delay_dr", "ab_ppo")
    use_ab = method == "ab_ppo"
    use_caps = method in ("caps_ppo", "pc_nsp", "pc_nsp_1step")
    use_predictor = method in ("nsp_ppo", "pc_nsp", "pc_nsp_1step")
    pred_horizon = 1 if method == "pc_nsp_1step" else 4
    ab_buf_len = 2  # fixed 2-step action buffer for AB-PPO

    policy_in_dim = obs_dim + (ab_buf_len * act_dim + 3 if use_ab else 0)

    ac_model = ActorCritic(act_dim=act_dim, hidden_dim=256)
    pred_model = ResidualDynamicsPredictor(obs_dim=obs_dim, hidden_dim=256)

    rng = jax.random.PRNGKey(seed)
    rng, k_ac, k_pred, k_env = jax.random.split(rng, 4)

    ac_params = ac_model.init(k_ac, jnp.zeros((1, policy_in_dim)))
    pred_params = pred_model.init(k_pred, jnp.zeros((1, obs_dim)), jnp.zeros((1, act_dim)))

    # Linear LR schedule
    lr_sched = optax.linear_schedule(cfg["lr"], cfg["lr"] * 0.1, num_updates * 4 * 8)
    ac_tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr_sched))
    ac_opt_state = ac_tx.init(ac_params)

    pred_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))
    pred_opt_state = pred_tx.init(pred_params)

    norm_stats = init_norm_stats(obs_dim)

    env_state = jax.jit(env.reset)(k_env)
    # Ring buffers for training delay (max_train_delay = 2)
    max_train_d = 2
    obs_buf = jnp.repeat(env_state.obs[:, None, :], max_train_d + 1, axis=1)  # (B, 3, obs_dim)
    act_buf = jnp.zeros((num_envs, max_train_d, act_dim), dtype=jnp.float32)
    rng, k_d = jax.random.split(rng)
    ep_delays = jax.random.randint(k_d, (num_envs,), 0, max_train_d + 1) if use_delay_train else jnp.zeros((num_envs,), dtype=jnp.int32)

    caps_t_coef = cfg["caps_t"] if use_caps else 0.0
    caps_s_coef = cfg["caps_s"] if use_caps else 0.0
    ent_coef = cfg["ent"]
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    num_minibatches = 8
    num_epochs = 4

    def build_policy_input(norm_del_obs, a_buf, d_vec):
        if not use_ab:
            return norm_del_obs
        flat_a = a_buf.reshape(a_buf.shape[0], -1)
        d_oh = jax.nn.one_hot(jnp.clip(d_vec, 0, 2), 3)
        return jnp.concatenate([norm_del_obs, flat_a, d_oh], axis=-1)

    @jax.jit
    def update_step(carry, _):
        (ac_params, ac_opt_state, pred_params, pred_opt_state,
         norm_stats, env_state, obs_buf, act_buf, ep_delays, rng) = carry

        def rollout_body(r_carry, _):
            e_state, o_buf, a_buf, e_del, r_key = r_carry
            r_key, k_act, k_del = jax.random.split(r_key, 3)

            # Gather delayed observation: o_buf[:, max_train_d - e_del, :]
            idx = max_train_d - e_del  # (B,)
            del_obs = o_buf[jnp.arange(num_envs), idx]  # (B, obs_dim)
            norm_del_obs = normalize_obs(norm_stats, del_obs)
            pol_in = build_policy_input(norm_del_obs, a_buf, e_del)

            mean, log_std, val = ac_model.apply(ac_params, pol_in)
            std = jnp.exp(log_std)
            raw_act = mean + std * jax.random.normal(k_act, mean.shape)
            act = jnp.clip(raw_act, -1.0, 1.0)
            log_p = gaussian_log_prob(mean, log_std, act)

            next_e_state = env.step(e_state, act)
            rew = next_e_state.reward
            done = next_e_state.done
            true_obs = e_state.obs
            next_true_obs = next_e_state.obs

            # Update ring buffers
            new_o_buf = jnp.concatenate([o_buf[:, 1:, :], next_true_obs[:, None, :]], axis=1)
            new_a_buf = jnp.concatenate([a_buf[:, 1:, :], act[:, None, :]], axis=1)

            # Reset ring buffers & resample delay where done == 1
            done_mask_o = done[:, None, None] > 0.5
            reset_o_buf = jnp.repeat(next_true_obs[:, None, :], max_train_d + 1, axis=1)
            new_o_buf = jnp.where(done_mask_o, reset_o_buf, new_o_buf)

            done_mask_a = done[:, None, None] > 0.5
            new_a_buf = jnp.where(done_mask_a, jnp.zeros_like(new_a_buf), new_a_buf)

            if use_delay_train:
                sampled_d = jax.random.randint(k_del, (num_envs,), 0, max_train_d + 1)
                new_e_del = jnp.where(done > 0.5, sampled_d, e_del)
            else:
                new_e_del = e_del

            trans = {
                "pol_in": pol_in,
                "act": act,
                "log_p": log_p,
                "val": val,
                "rew": rew,
                "done": done,
                "true_obs": true_obs,
                "next_true_obs": next_true_obs,
            }
            return (next_e_state, new_o_buf, new_a_buf, new_e_del, r_key), trans

        (env_state, obs_buf, act_buf, ep_delays, rng), traj = jax.lax.scan(
            rollout_body, (env_state, obs_buf, act_buf, ep_delays, rng), None, length=unroll_len
        )

        # Update running obs normalization with true_obs
        norm_stats = update_norm_stats(norm_stats, traj["true_obs"])

        # Bootstrap last value
        last_idx = max_train_d - ep_delays
        last_del_obs = obs_buf[jnp.arange(num_envs), last_idx]
        last_pol_in = build_policy_input(normalize_obs(norm_stats, last_del_obs), act_buf, ep_delays)
        _, _, last_val = ac_model.apply(ac_params, last_pol_in)

        # GAE
        def gae_body(gae_carry, xs):
            gae, next_v = gae_carry
            rew, val, done = xs
            mask = 1.0 - done
            delta = rew + gamma * next_v * mask - val
            gae = delta + gamma * gae_lambda * mask * gae
            return (gae, val), gae

        _, adv = jax.lax.scan(
            gae_body,
            (jnp.zeros((num_envs,), dtype=jnp.float32), last_val),
            (traj["rew"], traj["val"], traj["done"]),
            reverse=True,
        )
        ret = adv + traj["val"]

        # Next policy inputs for CAPS temporal smoothness
        # Shift pol_in by 1 step along time axis
        next_pol_in = jnp.concatenate([traj["pol_in"][1:], last_pol_in[None, :, :]], axis=0)
        not_done = 1.0 - traj["done"]

        # Flatten (T, B, ...) -> (T*B, ...)
        N = unroll_len * num_envs
        b_pol_in = traj["pol_in"].reshape(N, policy_in_dim)
        b_next_pol_in = next_pol_in.reshape(N, policy_in_dim)
        b_not_done = not_done.reshape(N)
        b_act = traj["act"].reshape(N, act_dim)
        b_log_p = traj["log_p"].reshape(N)
        b_adv = adv.reshape(N)
        b_ret = ret.reshape(N)
        b_adv = (b_adv - jnp.mean(b_adv)) / (jnp.std(b_adv) + 1e-8)

        mb_size = N // num_minibatches

        def ppo_epoch(e_carry, _):
            p, opt_s, r_k = e_carry
            r_k, k_perm, k_noise = jax.random.split(r_k, 3)
            perm = jax.random.permutation(k_perm, N).reshape(num_minibatches, mb_size)

            def mb_step(m_carry, mb_idx):
                mp, mopt, mk = m_carry
                mk, k_sp = jax.random.split(mk)

                s_in = b_pol_in[mb_idx]
                s_next = b_next_pol_in[mb_idx]
                nd = b_not_done[mb_idx]
                a = b_act[mb_idx]
                old_lp = b_log_p[mb_idx]
                ga = b_adv[mb_idx]
                gr = b_ret[mb_idx]
                s_pert = s_in + 0.05 * jax.random.normal(k_sp, s_in.shape)

                def loss_fn(params):
                    mean, log_std, val = ac_model.apply(params, s_in)
                    new_lp = gaussian_log_prob(mean, log_std, a)
                    ratio = jnp.exp(new_lp - old_lp)
                    pg1 = -ga * ratio
                    pg2 = -ga * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
                    vf_loss = 0.5 * jnp.mean(jnp.square(val - gr))
                    ent_loss = -jnp.mean(gaussian_entropy(log_std))

                    loss = pg_loss + 0.5 * vf_loss + ent_coef * ent_loss

                    if use_caps:
                        mean_next, _, _ = ac_model.apply(params, s_next)
                        mean_pert, _, _ = ac_model.apply(params, s_pert)
                        l_temp = jnp.mean(nd * jnp.mean(jnp.square(mean - mean_next), axis=-1))
                        l_spat = jnp.mean(jnp.square(mean - mean_pert))
                        loss = loss + caps_t_coef * l_temp + caps_s_coef * l_spat

                    return loss

                loss_val, grads = jax.value_and_grad(loss_fn)(mp)
                updates, mopt = ac_tx.update(grads, mopt, mp)
                mp = optax.apply_updates(mp, updates)
                return (mp, mopt, mk), loss_val

            (p, opt_s, r_k), losses = jax.lax.scan(mb_step, (p, opt_s, r_k), perm)
            return (p, opt_s, r_k), jnp.mean(losses)

        (ac_params, ac_opt_state, rng), ppo_losses = jax.lax.scan(
            ppo_epoch, (ac_params, ac_opt_state, rng), None, length=num_epochs
        )

        # Online self-supervised multi-step predictor update (zero extra env steps!)
        pred_loss_val = jnp.array(0.0, dtype=jnp.float32)
        if use_predictor:
            # Subsample 512 envs for fast online predictor updates: shape (T, 512, obs_dim)
            p_b = min(512, num_envs)
            norm_s = normalize_obs(norm_stats, traj["true_obs"][:, :p_b, :])
            norm_s_next = normalize_obs(norm_stats, traj["next_true_obs"][:, :p_b, :])
            acts_seq = traj["act"][:, :p_b, :]
            dones_seq = traj["done"][:, :p_b]

            # Build K-step windows from T=10 rollout: valid start indices 0 .. T - pred_horizon
            T_valid = unroll_len - pred_horizon + 1

            def pred_loss_fn(pp):
                total_l = 0.0
                for start_t in range(T_valid):
                    s_hat = norm_s[start_t]  # (p_b, obs_dim)
                    alive = jnp.ones((p_b,), dtype=jnp.float32)
                    for h in range(pred_horizon):
                        t = start_t + h
                        s_hat = jnp.clip(pred_model.apply(pp, s_hat, acts_seq[t]), -5.0, 5.0)
                        target = norm_s_next[t]
                        step_mse = jnp.mean(alive[:, None] * jnp.square(s_hat - target))
                        total_l = total_l + (0.85 ** h) * step_mse
                        alive = alive * (1.0 - dones_seq[t])
                return total_l / (T_valid * pred_horizon)

            def pred_step(p_carry, _):
                pp, popt = p_carry
                pl, pgrads = jax.value_and_grad(pred_loss_fn)(pp)
                pupd, popt = pred_tx.update(pgrads, popt, pp)
                pp = optax.apply_updates(pp, pupd)
                return (pp, popt), pl

            (pred_params, pred_opt_state), pls = jax.lax.scan(
                pred_step, (pred_params, pred_opt_state), None, length=2
            )
            pred_loss_val = jnp.mean(pls)

        metrics = {
            "mean_step_rew": jnp.mean(traj["rew"]),
            "ppo_loss": jnp.mean(ppo_losses),
            "pred_loss": pred_loss_val,
        }
        new_carry = (ac_params, ac_opt_state, pred_params, pred_opt_state,
                     norm_stats, env_state, obs_buf, act_buf, ep_delays, rng)
        return new_carry, metrics

    init_carry = (ac_params, ac_opt_state, pred_params, pred_opt_state,
                  norm_stats, env_state, obs_buf, act_buf, ep_delays, rng)
    final_carry, all_metrics = jax.lax.scan(update_step, init_carry, None, length=num_updates)
    jax.block_until_ready(all_metrics["mean_step_rew"])

    ac_params, _, pred_params, _, norm_stats, _, _, _, _, _ = final_carry
    train_sec = time.time() - t_start

    # Subsample learning curve (20 points)
    rew_curve = np.array(all_metrics["mean_step_rew"])
    idx_20 = np.linspace(0, len(rew_curve) - 1, 20, dtype=int)

    return {
        "ac_params": ac_params,
        "pred_params": pred_params,
        "norm_stats": norm_stats,
        "ac_model": ac_model,
        "pred_model": pred_model,
        "train_sec": float(train_sec),
        "final_pred_loss": float(all_metrics["pred_loss"][-1]),
        "rew_curve_20": [float(rew_curve[i]) for i in idx_20],
        "obs_dim": obs_dim,
        "act_dim": act_dim,
    }


# ---------------------------------------------------------------------------
# Comprehensive Evaluation (Delays, Jitter, Compound Physics Shifts, Diagnostics)
# ---------------------------------------------------------------------------

_EVAL_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _get_eval_runner(env_name: str, backend: str, eval_envs: int, episode_length: int,
                     gravity_scale: float, use_ab: bool, use_predictor: bool,
                     ac_model: ActorCritic, pred_model: ResidualDynamicsPredictor):
    cache_key = (env_name, backend, eval_envs, episode_length, float(gravity_scale), use_ab, use_predictor)
    if cache_key in _EVAL_CACHE:
        return _EVAL_CACHE[cache_key]

    env = make_env(env_name, batch_size=eval_envs, episode_length=episode_length,
                   backend=backend, gravity_scale=gravity_scale)
    act_dim = env.action_size
    max_d = 6

    @jax.jit
    def run_eval(ac_params, pred_params, norm_stats, delay, obs_noise_std, use_jitter, key):
        key, k_reset = jax.random.split(key)
        e_state = env.reset(k_reset)
        o_buf = jnp.repeat(e_state.obs[:, None, :], max_d + 1, axis=1)
        a_buf = jnp.zeros((eval_envs, max_d, act_dim), dtype=jnp.float32)
        ep_ret = jnp.zeros((eval_envs,), dtype=jnp.float32)
        ep_done = jnp.zeros((eval_envs,), dtype=jnp.bool_)

        def step_body(carry, _):
            es, ob, ab, ret, done_flag, r_k = carry
            r_k, k_n, k_j = jax.random.split(r_k, 3)

            d_lo = jnp.maximum(0, delay - 1)
            d_hi = jnp.minimum(max_d, delay + 1)
            d_jit = jax.random.randint(k_j, (eval_envs,), d_lo, d_hi + 1)
            d_eff = jnp.where(use_jitter & (delay > 0), d_jit, jnp.full((eval_envs,), delay, dtype=jnp.int32))
            del_obs = ob[jnp.arange(eval_envs), max_d - d_eff]

            del_obs = del_obs + obs_noise_std * jax.random.normal(k_n, del_obs.shape)

            norm_del_obs = normalize_obs(norm_stats, del_obs)
            norm_true_obs = normalize_obs(norm_stats, es.obs)

            if use_predictor:
                pred_obs = smith_predict_state(pred_model, pred_params, norm_del_obs, ab, delay)
                pred_err = jnp.mean(jnp.square(pred_obs - norm_true_obs))
                pol_in = pred_obs
            elif use_ab:
                flat_a = ab[:, -2:, :].reshape(eval_envs, -1)
                d_oh = jax.nn.one_hot(jnp.full((eval_envs,), jnp.minimum(delay, 2), dtype=jnp.int32), 3)
                pol_in = jnp.concatenate([norm_del_obs, flat_a, d_oh], axis=-1)
                pred_err = jnp.array(0.0, dtype=jnp.float32)
            else:
                pol_in = norm_del_obs
                pred_err = jnp.array(0.0, dtype=jnp.float32)

            mean, _, _ = ac_model.apply(ac_params, pol_in)
            act = jnp.clip(mean, -1.0, 1.0)

            next_es = env.step(es, act)
            alive = (~done_flag).astype(jnp.float32)
            ret = ret + alive * next_es.reward
            done_flag = done_flag | (next_es.done > 0.5)

            new_ob = jnp.concatenate([ob[:, 1:, :], next_es.obs[:, None, :]], axis=1)
            new_ab = jnp.concatenate([ab[:, 1:, :], act[:, None, :]], axis=1)

            return (next_es, new_ob, new_ab, ret, done_flag, r_k), (act, pol_in, pred_err, alive)

        (_, _, _, final_ret, _, _), (acts_t, pol_in_t, pred_err_t, alive_t) = jax.lax.scan(
            step_body, (e_state, o_buf, a_buf, ep_ret, ep_done, key), None, length=episode_length
        )
        return final_ret, acts_t, pol_in_t, pred_err_t, alive_t

    @jax.jit
    def est_lip(ac_params, s_batch, k):
        eps = 0.02 * jax.random.normal(k, s_batch.shape)
        m0, _, _ = ac_model.apply(ac_params, s_batch)
        m1, _, _ = ac_model.apply(ac_params, s_batch + eps)
        num = jnp.linalg.norm(m1 - m0, axis=-1)
        den = jnp.linalg.norm(eps, axis=-1) + 1e-8
        return jnp.mean(num / den)

    _EVAL_CACHE[cache_key] = (run_eval, est_lip)
    return run_eval, est_lip


def evaluate_policy(
    env_name: str,
    method: str,
    trained: Dict[str, Any],
    cfg: Dict[str, Any],
    delay: int,
    eval_envs: int = 64,
    episode_length: int = 1000,
    gravity_scale: float = 1.0,
    obs_noise_std: float = 0.0,
    jitter: bool = False,
    compute_diagnostics: bool = False,
    eval_seed: int = 12345,
) -> Dict[str, float]:
    use_ab = method == "ab_ppo"
    use_predictor = method in ("nsp_ppo", "pc_nsp", "pc_nsp_1step")
    run_eval, est_lip = _get_eval_runner(
        env_name, cfg["backend"], eval_envs, episode_length,
        gravity_scale, use_ab, use_predictor,
        trained["ac_model"], trained["pred_model"],
    )

    rets, acts_t, pol_in_t, pred_err_t, alive_t = run_eval(
        trained["ac_params"], trained["pred_params"], trained["norm_stats"],
        jnp.array(delay, dtype=jnp.int32),
        jnp.array(obs_noise_std, dtype=jnp.float32),
        jnp.array(jitter, dtype=jnp.bool_),
        jax.random.PRNGKey(eval_seed),
    )
    jax.block_until_ready(rets)
    rets_np = np.array(rets)

    out = {
        "mean_return": float(np.mean(rets_np)),
        "std_return": float(np.std(rets_np)),
        "median_return": float(np.median(rets_np)),
        "pred_mse": float(np.mean(np.array(pred_err_t))),
    }

    if compute_diagnostics:
        acts_np = np.array(acts_t)
        alive_np = np.array(alive_t)
        diff = np.linalg.norm(acts_np[1:] - acts_np[:-1], axis=-1)
        mask = alive_np[1:] * alive_np[:-1]
        out["action_jerk"] = float(np.sum(diff * mask) / (np.sum(mask) + 1e-8))

        a_seg = acts_np[:256] - np.mean(acts_np[:256], axis=0, keepdims=True)
        fft_mag = np.abs(np.fft.rfft(a_seg, axis=0)) ** 2
        hf_ratio = np.sum(fft_mag[32:]) / (np.sum(fft_mag[1:]) + 1e-8)
        out["hf_energy_ratio"] = float(hf_ratio)

        s_sample = pol_in_t[:200:4].reshape(-1, pol_in_t.shape[-1])
        out["policy_lipschitz"] = float(est_lip(trained["ac_params"], s_sample, jax.random.PRNGKey(eval_seed + 99)))

    return out


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=str, default="halfcheetah,hopper")
    parser.add_argument("--methods", type=str, default="ppo,delay_dr,ab_ppo,caps_ppo,nsp_ppo,pc_nsp,pc_nsp_1step")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--out", type=str, default="results.json")
    args = parser.parse_args()

    env_list = [e.strip() for e in args.envs.split(",") if e.strip()]
    method_list = [m.strip() for m in args.methods.split(",") if m.strip()]
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    results = {
        "meta": {
            "envs": env_list,
            "methods": method_list,
            "seeds": seed_list,
            "steps_scale": args.steps_scale,
            "jax_devices": [str(d) for d in jax.devices()],
        },
        "runs": [],
    }

    t_all = time.time()
    for env_name in env_list:
        cfg = dict(ENV_CONFIGS[env_name])
        cfg["steps"] = int(cfg["steps"] * args.steps_scale)
        for method in method_list:
            for seed in seed_list:
                print(f"\n=== [{env_name} | {method} | seed={seed}] training {cfg['steps']:,} steps ===", flush=True)
                trained = train_method(env_name, method, seed, cfg)
                print(f"    trained in {trained['train_sec']:.1f}s (pred_loss={trained['final_pred_loss']:.5f})", flush=True)

                # 1. Delay sweep Δ ∈ {0,1,2,3,4,5}
                delay_res = {}
                for d in [0, 1, 2, 3, 4, 5]:
                    ev = evaluate_policy(
                        env_name, method, trained, cfg, delay=d,
                        compute_diagnostics=(d in (0, 2, 4)),
                        eval_seed=1000 * seed + 100 + d,
                    )
                    delay_res[str(d)] = ev

                # 2. Stochastic jittery delay at Δ=2, 4
                jitter_res = {}
                for d in [2, 4]:
                    jitter_res[str(d)] = evaluate_policy(
                        env_name, method, trained, cfg, delay=d, jitter=True,
                        eval_seed=1000 * seed + 200 + d,
                    )

                # 3. Compound sim-to-real shifts: gravity 0.75x & 1.25x, obs noise σ=0.05 at Δ=0, 2, 4
                compound_res = {}
                for g_label, g_val in [("g0.75", 0.75), ("g1.25", 1.25)]:
                    for d in [0, 2, 4]:
                        compound_res[f"{g_label}_d{d}"] = evaluate_policy(
                            env_name, method, trained, cfg, delay=d, gravity_scale=g_val,
                            eval_seed=1000 * seed + 300 + d,
                        )
                for d in [0, 2, 4]:
                    compound_res[f"noise0.05_d{d}"] = evaluate_policy(
                        env_name, method, trained, cfg, delay=d, obs_noise_std=0.05,
                        eval_seed=1000 * seed + 400 + d,
                    )

                d0 = delay_res["0"]["mean_return"]
                d2 = delay_res["2"]["mean_return"]
                d4 = delay_res["4"]["mean_return"]
                lip = delay_res["0"].get("policy_lipschitz", 0.0)
                hf = delay_res["0"].get("hf_energy_ratio", 0.0)
                print(f"    EVAL Δ=0:{d0:.1f}  Δ=2:{d2:.1f}  Δ=4:{d4:.1f}  | L_π={lip:.3f}  HF={hf:.3f}", flush=True)

                results["runs"].append({
                    "env": env_name,
                    "method": method,
                    "seed": seed,
                    "train_sec": trained["train_sec"],
                    "final_pred_loss": trained["final_pred_loss"],
                    "rew_curve_20": trained["rew_curve_20"],
                    "delay": delay_res,
                    "jitter": jitter_res,
                    "compound": compound_res,
                })

                # Incremental checkpoint save
                with open(args.out, "w") as f:
                    json.dump(results, f)

    print(f"\nALL DONE in {(time.time()-t_all)/60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
