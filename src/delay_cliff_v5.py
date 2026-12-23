"""
Delay Cliff v5 — Comprehensive Ablation & Reviewer-Gap Suite (arXiv:2612.25689).

Pure JAX + Flax + Optax + Brax GPU-vectorized suite covering:
  Block 1 (Priority #1 & #6):
    - Matched Raw-vs-Normalized Observation Noise Evaluation across 5 Brax envs x 5 seeds:
        * vanilla_ppo      (nominal anchor)
        * pc_nsp_base      (caps_t=0.15, caps_s=0.10, lambda_c=0.0, Open-Loop)
        * pc_nsp_matched   (caps_t=0.15, caps_s=0.20, lambda_c=0.0, Open-Loop)
        * coupled_nsp      (caps_t=0.15, caps_s=0.10, lambda_c=0.20, evaluated BOTH
                            Open-Loop `coupled_ol` and Closed-Loop `coupled_filter`
                            on the EXACT same checkpoint)
    - Full stress-test battery:
        * Nominal (d=0), OOD fixed delays (d=3,4,5)
        * Raw obs noise (sigma=0.05, 0.10 at d=4, before Welford norm)
        * Welford-normalized obs noise (sigma=0.05, 0.10 at d=4, after Welford norm)
        * Gravity 1.25x at d=4, Jitter 4+-1, Laplace noise (sigma=0.05),
          AR(1) sensor drift (rho=0.95, sigma=0.05), 15% Packet Drop (ZOH)
        * Priority #6 Unknown / Misspecified Delay:
            - True d=4 with assumed d_hat in {2, 3, 4, 5, 6}
            - Unobserved variable actuator latency d_t ~ Unif{2..6} with d_hat=4
            - Combined obs+act delay: (d_obs=2, d_act=2) vs (d_obs=0, d_act=4)
  Block 2 (Priority #5):
    - Coupling-weight lambda_c sweep in {0.0, 0.025, 0.05, 0.10, 0.20, 0.40}
      across all 5 envs x 3 matched seeds (reusing lambda_c in {0.0, 0.20} from Block 1).
  Block 3 (Same-Checkpoint TD3 Confounding Ablation):
    - 3 envs (ant, halfcheetah, hopper) x 5 seeds:
      td3_pc_nsp and td3_coupled, each checkpoint evaluated BOTH Open-Loop and + Filter.
  Block 4 (Priority #7):
    - Inference latency (p50/p95/p99 ms), peak memory (MB), and max control frequency (Hz)
      on GPU and CPU for Vanilla PPO, AB-PPO (H=5), GRU-Delay, PC-NSP (OL, K=4),
      Coupled-NSP (OL, K=4), and Coupled-NSP + Filter (K=4).
"""

import argparse
import gc
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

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
# Networks (PPO, TD3, Dynamics Predictor, Kalman Belief Filter, GRU Baseline)
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    act_dim: int
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        a = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)))(x)
        a = nn.silu(a)
        a = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)))(a)
        a = nn.silu(a)
        mean = nn.Dense(self.act_dim, kernel_init=nn.initializers.orthogonal(0.01))(a)
        mean = jnp.tanh(mean)
        log_std = self.param("log_std", nn.initializers.constant(-0.5), (self.act_dim,))
        log_std = jnp.clip(log_std, -3.0, 0.5)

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
        h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden_dim)(x)))
        h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden_dim)(h)))
        delta = nn.Dense(self.obs_dim, kernel_init=nn.initializers.orthogonal(0.01))(h)
        return obs + delta


class KalmanBeliefFilter(nn.Module):
    obs_dim: int
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, pred_obs: jnp.ndarray, noisy_obs: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        innov = jnp.abs(noisy_obs - pred_obs)
        x = jnp.concatenate([pred_obs, noisy_obs, innov], axis=-1)
        h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden_dim)(x)))
        h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden_dim)(h)))
        logits = nn.Dense(
            self.obs_dim,
            kernel_init=nn.initializers.orthogonal(0.01),
            bias_init=nn.initializers.constant(1.5),
        )(h)
        gain = jax.nn.sigmoid(logits)
        return jnp.clip((1.0 - gain) * pred_obs + gain * noisy_obs, -5.0, 5.0), gain


class GRUDelayPolicy(nn.Module):
    act_dim: int
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, carry: jnp.ndarray, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        gru = nn.GRUCell(features=self.hidden_dim)
        new_carry, h = gru(carry, x)
        h = nn.silu(nn.Dense(self.hidden_dim)(h))
        mean = jnp.tanh(nn.Dense(self.act_dim, kernel_init=nn.initializers.orthogonal(0.01))(h))
        return new_carry, mean


class TD3Actor(nn.Module):
    act_dim: int
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = nn.silu(nn.Dense(self.hidden_dim)(x))
        h = nn.silu(nn.Dense(self.hidden_dim)(h))
        return jnp.tanh(nn.Dense(self.act_dim, kernel_init=nn.initializers.orthogonal(0.01))(h))


class TD3TwinCritic(nn.Module):
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x: jnp.ndarray, a: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        xa = jnp.concatenate([x, a], axis=-1)
        h1 = nn.silu(nn.Dense(self.hidden_dim)(xa))
        h1 = nn.silu(nn.Dense(self.hidden_dim)(h1))
        q1 = nn.Dense(1)(h1).squeeze(-1)

        h2 = nn.silu(nn.Dense(self.hidden_dim)(xa))
        h2 = nn.silu(nn.Dense(self.hidden_dim)(h2))
        q2 = nn.Dense(1)(h2).squeeze(-1)
        return q1, q2


# ---------------------------------------------------------------------------
# Welford Running Observation Normalization & Gaussian Helpers
# ---------------------------------------------------------------------------

def init_norm_stats(obs_dim: int) -> Dict[str, jnp.ndarray]:
    return {
        "mean": jnp.zeros((obs_dim,), dtype=jnp.float32),
        "var": jnp.ones((obs_dim,), dtype=jnp.float32),
        "count": jnp.array(1e-4, dtype=jnp.float32),
    }


def update_norm_stats(stats: Dict[str, jnp.ndarray], batch_obs: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    flat = batch_obs.reshape(-1, batch_obs.shape[-1])
    b_mean = jnp.mean(flat, axis=0)
    b_var = jnp.var(flat, axis=0)
    b_count = jnp.array(flat.shape[0], dtype=jnp.float32)

    delta = b_mean - stats["mean"]
    tot_count = stats["count"] + b_count
    new_mean = stats["mean"] + delta * (b_count / tot_count)
    m2 = stats["var"] * stats["count"] + b_var * b_count + jnp.square(delta) * stats["count"] * b_count / tot_count
    return {"mean": new_mean, "var": jnp.maximum(m2 / tot_count, 1e-6), "count": tot_count}


def normalize_obs(stats: Dict[str, jnp.ndarray], obs: jnp.ndarray) -> jnp.ndarray:
    return jnp.clip((obs - stats["mean"]) / jnp.sqrt(stats["var"] + 1e-6), -5.0, 5.0)


def gaussian_log_prob(mean: jnp.ndarray, log_std: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
    std = jnp.exp(log_std)
    var = std * std
    log_p = -0.5 * (jnp.square(action - mean) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
    return jnp.sum(log_p, axis=-1)


def gaussian_entropy(log_std: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1)


# ---------------------------------------------------------------------------
# Environment Helpers
# ---------------------------------------------------------------------------

ENV_CONFIGS = {
    "ant":         {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "backend": "spring"},
    "halfcheetah": {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "backend": "spring"},
    "hopper":      {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "backend": "spring"},
    "walker2d":    {"steps": 16_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "backend": "spring"},
    "humanoid":    {"steps": 20_000_000, "num_envs": 2048, "unroll": 10, "lr": 3e-4, "ent": 1e-2, "backend": "spring"},
}


def make_env(env_name: str, batch_size: Optional[int], episode_length: int = 1000,
             backend: str = "spring", gravity_scale: float = 1.0):
    last_err = None
    env = None
    for b in [backend, "spring", "positional", "generalized"]:
        try:
            kwargs = dict(env_name=env_name, episode_length=episode_length, auto_reset=True, backend=b)
            if batch_size is not None:
                kwargs["batch_size"] = batch_size
            env = envs.create(**kwargs)
            break
        except Exception as e:
            last_err = e
    if env is None:
        raise RuntimeError(f"Failed to create env {env_name}: {last_err}")

    if abs(gravity_scale - 1.0) > 1e-6:
        try:
            sys_obj = env.unwrapped.sys
            if hasattr(sys_obj, "gravity"):
                env.unwrapped.sys = sys_obj.replace(gravity=sys_obj.gravity * gravity_scale)
            elif hasattr(sys_obj, "opt") and hasattr(sys_obj.opt, "gravity"):
                env.unwrapped.sys = sys_obj.replace(opt=sys_obj.opt.replace(gravity=sys_obj.opt.gravity * gravity_scale))
        except Exception as e:
            print(f"[warn] gravity_scale={gravity_scale} skipped for {env_name}: {e}", flush=True)
    return env


def smith_predict_state(
    pred_model: ResidualDynamicsPredictor,
    pred_params: Any,
    norm_delayed_obs: jnp.ndarray,
    act_buf: jnp.ndarray,
    delay: Any,
) -> jnp.ndarray:
    max_d = act_buf.shape[1]

    def body_fn(i, s):
        a = act_buf[:, max_d - delay + i, :]
        return jnp.clip(pred_model.apply(pred_params, s, a), -5.0, 5.0)

    return jax.lax.fori_loop(0, delay, body_fn, norm_delayed_obs)


# ---------------------------------------------------------------------------
# PPO Training (Vanilla, PC-NSP Base, PC-NSP Matched-Reg, Coupled-NSP, lambda_c sweep)
# ---------------------------------------------------------------------------

def train_ppo_v5(
    env_name: str,
    seed: int,
    cfg: Dict[str, Any],
    caps_t: float,
    caps_s: float,
    lambda_c: float,
    use_predictor: bool,
    train_filter: bool,
) -> Dict[str, Any]:
    t_start = time.time()
    num_envs = cfg["num_envs"]
    unroll_len = cfg["unroll"]
    total_steps = cfg["steps"]
    num_updates = max(1, total_steps // (num_envs * unroll_len))
    backend = cfg["backend"]

    env = make_env(env_name, batch_size=num_envs, backend=backend)
    obs_dim = env.observation_size
    act_dim = env.action_size

    use_caps = (caps_t > 0.0) or (caps_s > 0.0)
    use_couple = lambda_c > 0.0
    pred_horizon = 4

    ac_model = ActorCritic(act_dim=act_dim, hidden_dim=256)
    pred_model = ResidualDynamicsPredictor(obs_dim=obs_dim, hidden_dim=256)
    filt_model = KalmanBeliefFilter(obs_dim=obs_dim, hidden_dim=128)

    rng = jax.random.PRNGKey(seed)
    rng, k_ac, k_pred, k_filt, k_env = jax.random.split(rng, 5)

    ac_params = ac_model.init(k_ac, jnp.zeros((1, obs_dim)))
    pred_params = pred_model.init(k_pred, jnp.zeros((1, obs_dim)), jnp.zeros((1, act_dim)))
    filt_params = filt_model.init(k_filt, jnp.zeros((1, obs_dim)), jnp.zeros((1, obs_dim)))

    lr_sched = optax.linear_schedule(cfg["lr"], cfg["lr"] * 0.1, num_updates * 4 * 8)
    ac_tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr_sched))
    ac_opt_state = ac_tx.init(ac_params)

    pred_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))
    pred_opt_state = pred_tx.init(pred_params)

    filt_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))
    filt_opt_state = filt_tx.init(filt_params)

    norm_stats = init_norm_stats(obs_dim)
    env_state = jax.jit(env.reset)(k_env)

    ent_coef = cfg["ent"]
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    num_minibatches = 8
    num_epochs = 4

    @jax.jit
    def update_step(carry, _):
        (ac_params, ac_opt_state, pred_params, pred_opt_state,
         filt_params, filt_opt_state, norm_stats, env_state, rng) = carry

        def rollout_body(r_carry, _):
            e_state, r_key = r_carry
            r_key, k_act = jax.random.split(r_key)
            true_obs = e_state.obs
            norm_obs = normalize_obs(norm_stats, true_obs)
            mean, log_std, val = ac_model.apply(ac_params, norm_obs)
            std = jnp.exp(log_std)
            act = jnp.clip(mean + std * jax.random.normal(k_act, mean.shape), -1.0, 1.0)
            log_p = gaussian_log_prob(mean, log_std, act)

            next_e_state = env.step(e_state, act)
            trans = {
                "pol_in": norm_obs,
                "act": act,
                "log_p": log_p,
                "val": val,
                "rew": next_e_state.reward,
                "done": next_e_state.done,
                "true_obs": true_obs,
                "next_true_obs": next_e_state.obs,
            }
            return (next_e_state, r_key), trans

        (env_state, rng), traj = jax.lax.scan(rollout_body, (env_state, rng), None, length=unroll_len)

        norm_stats = update_norm_stats(norm_stats, traj["true_obs"])
        last_pol_in = normalize_obs(norm_stats, env_state.obs)
        _, _, last_val = ac_model.apply(ac_params, last_pol_in)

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

        next_pol_in = jnp.concatenate([traj["pol_in"][1:], last_pol_in[None, :, :]], axis=0)
        not_done = 1.0 - traj["done"]

        N = unroll_len * num_envs
        b_pol_in = traj["pol_in"].reshape(N, obs_dim)
        b_next_pol_in = next_pol_in.reshape(N, obs_dim)
        b_not_done = not_done.reshape(N)
        b_act = traj["act"].reshape(N, act_dim)
        b_log_p = traj["log_p"].reshape(N)
        b_adv = adv.reshape(N)
        b_ret = ret.reshape(N)
        b_adv = (b_adv - jnp.mean(b_adv)) / (jnp.std(b_adv) + 1e-8)

        mb_size = N // num_minibatches
        p_sg = jax.lax.stop_gradient(pred_params)

        def ppo_epoch(e_carry, _):
            p, opt_s, r_k = e_carry
            r_k, k_perm = jax.random.split(r_k)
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

                    if use_caps or use_couple:
                        mean_next, _, _ = ac_model.apply(params, s_next)
                        if caps_t > 0.0:
                            l_temp = jnp.mean(nd * jnp.mean(jnp.square(mean - mean_next), axis=-1))
                            loss = loss + caps_t * l_temp
                        if caps_s > 0.0:
                            mean_pert, _, _ = ac_model.apply(params, s_pert)
                            l_spat = jnp.mean(jnp.square(mean - mean_pert))
                            loss = loss + caps_s * l_spat
                        if use_couple:
                            s_pred_next = jnp.clip(pred_model.apply(p_sg, s_in, a), -5.0, 5.0)
                            mean_pred, _, _ = ac_model.apply(params, s_pred_next)
                            l_couple = jnp.mean(nd * jnp.mean(jnp.square(mean_pred - mean_next), axis=-1))
                            loss = loss + lambda_c * l_couple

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

        # Online self-supervised K=4 predictor update
        pred_loss_val = jnp.array(0.0, dtype=jnp.float32)
        if use_predictor:
            p_b = min(512, num_envs)
            norm_s = normalize_obs(norm_stats, traj["true_obs"][:, :p_b, :])
            norm_s_next = normalize_obs(norm_stats, traj["next_true_obs"][:, :p_b, :])
            acts_seq = traj["act"][:, :p_b, :]
            dones_seq = traj["done"][:, :p_b]
            T_valid = unroll_len - pred_horizon + 1

            def pred_loss_fn(pp):
                total_l = 0.0
                for start_t in range(T_valid):
                    s_hat = norm_s[start_t]
                    alive = jnp.ones((p_b,), dtype=jnp.float32)
                    for h in range(pred_horizon):
                        t = start_t + h
                        s_hat = jnp.clip(pred_model.apply(pp, s_hat, acts_seq[t]), -5.0, 5.0)
                        step_mse = jnp.mean(alive[:, None] * jnp.square(s_hat - norm_s_next[t]))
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

            if train_filter:
                rng, r_sig, r_eps = jax.random.split(rng, 3)
                sig_choices = jnp.array([0.0, 0.03, 0.06, 0.10], dtype=jnp.float32)
                sig_env = sig_choices[jax.random.randint(r_sig, (p_b,), 0, 4)]
                noisy_seq = jnp.clip(
                    norm_s + sig_env[None, :, None] * jax.random.normal(r_eps, norm_s.shape),
                    -5.0, 5.0,
                )
                p_sg_f = jax.lax.stop_gradient(pred_params)

                def filt_loss_fn(fp):
                    def fscan(prev_bar, tinp):
                        sn, a_prev, d_prev = tinp
                        pr = jnp.clip(pred_model.apply(p_sg_f, prev_bar, a_prev), -5.0, 5.0)
                        bs, _ = filt_model.apply(fp, pr, sn)
                        bs = jnp.where(d_prev[:, None] > 0.5, sn, bs)
                        return bs, bs
                    _, rest = jax.lax.scan(fscan, noisy_seq[0], (noisy_seq[1:], acts_seq[:-1], dones_seq[:-1]))
                    bar_seq = jnp.concatenate([noisy_seq[0:1], rest], axis=0)
                    return jnp.mean(jnp.square(bar_seq[2:] - norm_s[2:]))

                def filt_step(f_carry, _):
                    fp, fopt = f_carry
                    fl, fgrads = jax.value_and_grad(filt_loss_fn)(fp)
                    fupd, fopt = filt_tx.update(fgrads, fopt, fp)
                    fp = optax.apply_updates(fp, fupd)
                    return (fp, fopt), fl

                (filt_params, filt_opt_state), _ = jax.lax.scan(
                    filt_step, (filt_params, filt_opt_state), None, length=2
                )

        metrics = {"mean_step_rew": jnp.mean(traj["rew"]), "pred_loss": pred_loss_val}
        new_carry = (ac_params, ac_opt_state, pred_params, pred_opt_state,
                     filt_params, filt_opt_state, norm_stats, env_state, rng)
        return new_carry, metrics

    init_carry = (ac_params, ac_opt_state, pred_params, pred_opt_state,
                  filt_params, filt_opt_state, norm_stats, env_state, rng)
    final_carry, all_metrics = jax.lax.scan(update_step, init_carry, None, length=num_updates)
    jax.block_until_ready(all_metrics["mean_step_rew"])

    ac_params, _, pred_params, _, filt_params, _, norm_stats, _, _ = final_carry
    train_sec = time.time() - t_start
    rew_curve = np.array(all_metrics["mean_step_rew"])
    idx_20 = np.linspace(0, len(rew_curve) - 1, 20, dtype=int)

    return {
        "ac_params": ac_params,
        "pred_params": pred_params,
        "filt_params": filt_params,
        "norm_stats": norm_stats,
        "ac_model": ac_model,
        "pred_model": pred_model,
        "filt_model": filt_model,
        "train_sec": round(float(train_sec), 1),
        "final_pred_loss": float(all_metrics["pred_loss"][-1]),
        "rew_curve_20": [round(float(rew_curve[i]), 4) for i in idx_20],
        "obs_dim": obs_dim,
        "act_dim": act_dim,
    }


# ---------------------------------------------------------------------------
# Unified JIT Evaluation Harness (PPO & TD3)
# ---------------------------------------------------------------------------

_EVAL_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _get_unified_eval(
    env_name: str,
    backend: str,
    eval_envs: int,
    episode_length: int,
    gravity_scale: float,
    algo: str,            # "ppo" or "td3"
    use_predictor: bool,
    use_filter: bool,
    policy_model: Any,
    pred_model: ResidualDynamicsPredictor,
    filt_model: KalmanBeliefFilter,
):
    ckey = (env_name, backend, eval_envs, episode_length, round(float(gravity_scale), 4), algo, use_predictor, use_filter)
    if ckey in _EVAL_CACHE:
        return _EVAL_CACHE[ckey]

    env = make_env(env_name, batch_size=eval_envs, episode_length=episode_length,
                   backend=backend, gravity_scale=gravity_scale)
    act_dim = env.action_size
    obs_dim = env.observation_size
    max_d = 6

    @jax.jit
    def run_eval(
        pol_params, pred_params, filt_params, norm_stats,
        obs_delay, act_delay, pred_delay,
        raw_noise_std, norm_noise_std, noise_mode,
        jitter_mode, pkt_drop_prob, key
    ):
        key, k_reset = jax.random.split(key)
        e_state = env.reset(k_reset)
        o_buf = jnp.repeat(e_state.obs[:, None, :], max_d + 1, axis=1)
        a_ext = jnp.zeros((eval_envs, max_d + 1, act_dim), dtype=jnp.float32)
        ep_ret = jnp.zeros((eval_envs,), dtype=jnp.float32)
        ep_done = jnp.zeros((eval_envs,), dtype=jnp.bool_)
        init_norm = normalize_obs(norm_stats, e_state.obs)
        ar1_init = jnp.zeros((eval_envs, obs_dim), dtype=jnp.float32)

        def step_body(carry, t_step):
            es, ob, a_e, ret, done_flag, bar_s, last_recv, ar1_st, r_k = carry
            r_k, k_n1, k_n2, k_j, k_drop = jax.random.split(r_k, 5)

            # Observation delay selection
            d_lo = jnp.maximum(0, obs_delay - 1)
            d_hi = jnp.minimum(max_d, obs_delay + 1)
            d_jit = jax.random.randint(k_j, (eval_envs,), d_lo, d_hi + 1)
            d_obs_eff = jnp.where(
                (jitter_mode == 1) & (obs_delay > 0),
                d_jit,
                jnp.full((eval_envs,), obs_delay, dtype=jnp.int32),
            )
            del_obs = ob[jnp.arange(eval_envs), max_d - d_obs_eff]

            # 1) Raw observation-space noise (BEFORE Welford normalization)
            del_obs = del_obs + raw_noise_std * jax.random.normal(k_n1, del_obs.shape)
            norm_del_obs = normalize_obs(norm_stats, del_obs)

            # 2) Welford-normalized observation-space noise (AFTER normalization)
            eps_gauss = norm_noise_std * jax.random.normal(k_n2, norm_del_obs.shape)
            u_lap = jax.random.uniform(k_n2, norm_del_obs.shape, minval=-0.5 + 1e-6, maxval=0.5 - 1e-6)
            eps_lap = -(norm_noise_std / jnp.sqrt(2.0)) * jnp.sign(u_lap) * jnp.log1p(-2.0 * jnp.abs(u_lap))
            ar1_next = 0.95 * ar1_st + norm_noise_std * jnp.sqrt(1.0 - 0.95 * 0.95) * jax.random.normal(k_n2, norm_del_obs.shape)
            norm_eps = jnp.where(noise_mode == 1, eps_lap, jnp.where(noise_mode == 2, ar1_next, eps_gauss))
            norm_del_obs = jnp.clip(norm_del_obs + norm_eps, -5.0, 5.0)

            # 3) Packet drop (Zero-Order Hold)
            drop_mask = (jax.random.uniform(k_drop, (eval_envs, 1)) < pkt_drop_prob) & (t_step > 0)
            norm_del_obs = jnp.where(drop_mask, last_recv, norm_del_obs)
            new_last_recv = norm_del_obs

            # 4) State estimation (Open-Loop Smith Predictor vs Closed-Loop + Kalman Filter)
            a_b = a_e[:, 1:, :]
            new_bar = bar_s
            if use_predictor:
                if use_filter:
                    prev_a = a_e[:, max_d - pred_delay, :]
                    pr_d = jnp.clip(pred_model.apply(pred_params, bar_s, prev_a), -5.0, 5.0)
                    fs, _ = filt_model.apply(filt_params, pr_d, norm_del_obs)
                    new_bar = jnp.where(t_step > pred_delay, fs, norm_del_obs)
                    pol_in = smith_predict_state(pred_model, pred_params, new_bar, a_b, pred_delay)
                else:
                    pol_in = smith_predict_state(pred_model, pred_params, norm_del_obs, a_b, pred_delay)
            else:
                pol_in = norm_del_obs

            if algo == "ppo":
                mean, _, _ = policy_model.apply(pol_params, pol_in)
                act = jnp.clip(mean, -1.0, 1.0)
            else:
                act = jnp.clip(policy_model.apply(pol_params, pol_in), -1.0, 1.0)

            # 5) Actuator delay (fixed act_delay or unobserved variable latency Unif{2..6})
            d_var_act = jax.random.randint(k_j, (eval_envs,), 2, 7)
            a_var = a_b[jnp.arange(eval_envs), max_d - d_var_act]
            a_fixed = a_b[:, max_d - jnp.maximum(act_delay, 1), :]
            a_applied = jnp.where(
                jitter_mode == 2,
                a_var,
                jnp.where(act_delay > 0, a_fixed, act),
            )

            next_es = env.step(es, a_applied)
            alive = (~done_flag).astype(jnp.float32)
            ret = ret + alive * next_es.reward
            done_flag = done_flag | (next_es.done > 0.5)

            new_ob = jnp.concatenate([ob[:, 1:, :], next_es.obs[:, None, :]], axis=1)
            new_ae = jnp.concatenate([a_e[:, 1:, :], act[:, None, :]], axis=1)
            return (next_es, new_ob, new_ae, ret, done_flag, new_bar, new_last_recv, ar1_next, r_k), None

        (_, _, _, final_ret, _, _, _, _, _), _ = jax.lax.scan(
            step_body,
            (e_state, o_buf, a_ext, ep_ret, ep_done, init_norm, init_norm, ar1_init, key),
            jnp.arange(episode_length),
        )
        return final_ret

    _EVAL_CACHE[ckey] = run_eval
    return run_eval


def run_eval_scenario(
    env_name: str,
    backend: str,
    trained: Dict[str, Any],
    algo: str,
    use_predictor: bool,
    use_filter: bool,
    obs_delay: int = 0,
    act_delay: int = 0,
    pred_delay: Optional[int] = None,
    gravity_scale: float = 1.0,
    raw_noise_std: float = 0.0,
    norm_noise_std: float = 0.0,
    noise_mode: int = 0,
    jitter_mode: int = 0,
    pkt_drop_prob: float = 0.0,
    eval_envs: int = 64,
    episode_length: int = 1000,
    eval_seed: int = 12345,
) -> Dict[str, float]:
    if pred_delay is None:
        pred_delay = obs_delay + act_delay
    pol_model = trained["ac_model"] if algo == "ppo" else trained["actor_model"]
    pol_params = trained["ac_params"] if algo == "ppo" else trained["actor_params"]
    fn = _get_unified_eval(
        env_name, backend, eval_envs, episode_length, gravity_scale,
        algo, use_predictor, use_filter,
        pol_model, trained["pred_model"], trained["filt_model"],
    )
    rets = fn(
        pol_params, trained["pred_params"], trained["filt_params"], trained["norm_stats"],
        jnp.int32(obs_delay), jnp.int32(act_delay), jnp.int32(pred_delay),
        jnp.float32(raw_noise_std), jnp.float32(norm_noise_std), jnp.int32(noise_mode),
        jnp.int32(jitter_mode), jnp.float32(pkt_drop_prob),
        jax.random.PRNGKey(eval_seed),
    )
    jax.block_until_ready(rets)
    r = np.array(rets)
    return {
        "mean_return": round(float(np.mean(r)), 2),
        "std_return": round(float(np.std(r)), 2),
        "median_return": round(float(np.median(r)), 2),
    }


def evaluate_full_battery(
    env_name: str,
    backend: str,
    trained: Dict[str, Any],
    algo: str,
    use_predictor: bool,
    use_filter: bool,
    seed: int,
    include_p6: bool = True,
) -> Dict[str, Dict[str, float]]:
    base = 1000 * seed + (500 if use_filter else 0)
    kw = dict(env_name=env_name, backend=backend, trained=trained, algo=algo,
              use_predictor=use_predictor, use_filter=use_filter)
    out = {}
    # Nominal & OOD fixed delays
    for d in [0, 3, 4, 5]:
        out[f"d{d}"] = run_eval_scenario(**kw, obs_delay=d, eval_seed=base + 10 + d)
    # Matched Raw vs Welford-Normalized Noise at d=4
    out["raw_noise_0.05_d4"] = run_eval_scenario(**kw, obs_delay=4, raw_noise_std=0.05, eval_seed=base + 21)
    out["raw_noise_0.10_d4"] = run_eval_scenario(**kw, obs_delay=4, raw_noise_std=0.10, eval_seed=base + 22)
    out["norm_noise_0.05_d4"] = run_eval_scenario(**kw, obs_delay=4, norm_noise_std=0.05, eval_seed=base + 23)
    out["norm_noise_0.10_d4"] = run_eval_scenario(**kw, obs_delay=4, norm_noise_std=0.10, eval_seed=base + 24)
    # Compound shifts at d=4
    out["g1.25_d4"] = run_eval_scenario(**kw, obs_delay=4, gravity_scale=1.25, eval_seed=base + 31)
    out["jitter_d4"] = run_eval_scenario(**kw, obs_delay=4, jitter_mode=1, eval_seed=base + 32)
    out["laplace_0.05_d4"] = run_eval_scenario(**kw, obs_delay=4, norm_noise_std=0.05, noise_mode=1, eval_seed=base + 33)
    out["ar1_drift_d4"] = run_eval_scenario(**kw, obs_delay=4, norm_noise_std=0.05, noise_mode=2, eval_seed=base + 34)
    out["pkt_drop_15_d4"] = run_eval_scenario(**kw, obs_delay=4, pkt_drop_prob=0.15, eval_seed=base + 35)

    # Priority #6: Delay Estimation Error / Unknown Delay Stress Tests
    if include_p6:
        for d_hat in [2, 3, 4, 5, 6]:
            out[f"misspec_d4_hat{d_hat}"] = run_eval_scenario(
                **kw, obs_delay=4, pred_delay=d_hat, eval_seed=base + 40 + d_hat
            )
        out["unobs_var_d2to6_hat4"] = run_eval_scenario(
            **kw, obs_delay=0, act_delay=0, pred_delay=4, jitter_mode=2, eval_seed=base + 51
        )
        out["comb_obs2_act2"] = run_eval_scenario(
            **kw, obs_delay=2, act_delay=2, pred_delay=4, eval_seed=base + 52
        )
        out["comb_obs0_act4"] = run_eval_scenario(
            **kw, obs_delay=0, act_delay=4, pred_delay=4, eval_seed=base + 53
        )
    return out


def evaluate_sweep_battery(
    env_name: str, backend: str, trained: Dict[str, Any], seed: int
) -> Dict[str, Dict[str, float]]:
    base = 2000 * seed
    kw = dict(env_name=env_name, backend=backend, trained=trained, algo="ppo",
              use_predictor=True, use_filter=False)
    return {
        "d0": run_eval_scenario(**kw, obs_delay=0, eval_seed=base + 10),
        "d4": run_eval_scenario(**kw, obs_delay=4, eval_seed=base + 14),
        "g1.25_d4": run_eval_scenario(**kw, obs_delay=4, gravity_scale=1.25, eval_seed=base + 31),
        "raw_noise_0.05_d4": run_eval_scenario(**kw, obs_delay=4, raw_noise_std=0.05, eval_seed=base + 21),
        "norm_noise_0.05_d4": run_eval_scenario(**kw, obs_delay=4, norm_noise_std=0.05, eval_seed=base + 23),
        "jitter_d4": run_eval_scenario(**kw, obs_delay=4, jitter_mode=1, eval_seed=base + 32),
    }


# ---------------------------------------------------------------------------
# Block 3: Same-Checkpoint TD3 Confounding Ablation
# ---------------------------------------------------------------------------

def train_td3_v5(
    env_name: str,
    method: str,      # "td3_pc_nsp" or "td3_coupled"
    seed: int,
    total_steps: int = 2_000_000,
) -> Dict[str, Any]:
    assert method in ("td3_pc_nsp", "td3_coupled")
    num_envs = 256
    chunk_len = 8
    buf_cap = 160_000
    batch_size = 256
    grad_steps_per_chunk = 32
    num_chunks = max(1, total_steps // (num_envs * chunk_len))

    env = make_env(env_name, batch_size=None, backend="spring")
    obs_dim = env.observation_size
    act_dim = env.action_size
    lambda_c = 0.20 if method == "td3_coupled" else 0.0
    caps_s = 0.10
    caps_t = 0.15

    key = jax.random.PRNGKey(seed * 2027 + 13)
    key, k_res, k_act, k_cri, k_pred, k_filt = jax.random.split(key, 6)

    reset_fn = jax.jit(jax.vmap(env.reset))
    step_fn = jax.jit(jax.vmap(env.step))
    env_state = reset_fn(jax.random.split(k_res, num_envs))
    norm_stats = update_norm_stats(init_norm_stats(obs_dim), env_state.obs)

    actor_model = TD3Actor(act_dim=act_dim)
    critic_model = TD3TwinCritic()
    actor_params = actor_model.init(k_act, jnp.zeros((1, obs_dim)))
    critic_params = critic_model.init(k_cri, jnp.zeros((1, obs_dim)), jnp.zeros((1, act_dim)))
    actor_targ = actor_params
    critic_targ = critic_params

    actor_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-4))
    critic_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-4))
    actor_opt = actor_tx.init(actor_params)
    critic_opt = critic_tx.init(critic_params)

    pred_model = ResidualDynamicsPredictor(obs_dim=obs_dim)
    pred_params = pred_model.init(k_pred, jnp.zeros((1, obs_dim)), jnp.zeros((1, act_dim)))
    pred_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))
    pred_opt = pred_tx.init(pred_params)

    filt_model = KalmanBeliefFilter(obs_dim=obs_dim)
    filt_params = filt_model.init(k_filt, jnp.zeros((1, obs_dim)), jnp.zeros((1, obs_dim)))
    filt_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))
    filt_opt = filt_tx.init(filt_params)

    buf_x = jnp.zeros((buf_cap, obs_dim), dtype=jnp.float32)
    buf_a = jnp.zeros((buf_cap, act_dim), dtype=jnp.float32)
    buf_r = jnp.zeros((buf_cap,), dtype=jnp.float32)
    buf_nx = jnp.zeros((buf_cap, obs_dim), dtype=jnp.float32)
    buf_d = jnp.zeros((buf_cap,), dtype=jnp.float32)
    buf_ptr = jnp.int32(0)
    buf_size = jnp.int32(0)

    @jax.jit
    def chunk_step(
        env_state,
        buf_x, buf_a, buf_r, buf_nx, buf_d, buf_ptr, buf_size,
        actor_params, actor_targ, actor_opt,
        critic_params, critic_targ, critic_opt,
        pred_params, pred_opt,
        filt_params, filt_opt,
        norm_stats, rng, chunk_idx
    ):
        def collect_one(carry, _):
            st, r = carry
            r, r_exp = jax.random.split(r)
            n_true = normalize_obs(norm_stats, st.obs)
            raw_a = actor_model.apply(actor_params, n_true)
            act = jnp.clip(raw_a + 0.15 * jax.random.normal(r_exp, raw_a.shape), -1.0, 1.0)
            act = jnp.where(chunk_idx < 4, jax.random.uniform(r_exp, raw_a.shape, minval=-1.0, maxval=1.0), act)
            nst = step_fn(st, act)
            done = nst.done.astype(jnp.float32)
            n_next_true = normalize_obs(norm_stats, nst.obs)
            return (nst, r), (st.obs, nst.obs, n_true, act, nst.reward, n_next_true, done)

        (env_state, rng), traj = jax.lax.scan(collect_one, (env_state, rng), None, length=chunk_len)
        raw_s, raw_ns, xs, acts, rews, nxs, dones = traj
        norm_stats = update_norm_stats(norm_stats, raw_s)
        n_s_seq = normalize_obs(norm_stats, raw_s)
        n_ns_seq = normalize_obs(norm_stats, raw_ns)

        n_new = chunk_len * num_envs
        idxs = (buf_ptr + jnp.arange(n_new)) % buf_cap
        buf_x = buf_x.at[idxs].set(xs.reshape(n_new, obs_dim))
        buf_a = buf_a.at[idxs].set(acts.reshape(n_new, act_dim))
        buf_r = buf_r.at[idxs].set(rews.reshape(n_new))
        buf_nx = buf_nx.at[idxs].set(nxs.reshape(n_new, obs_dim))
        buf_d = buf_d.at[idxs].set(dones.reshape(n_new))
        buf_ptr = (buf_ptr + n_new) % buf_cap
        buf_size = jnp.minimum(buf_cap, buf_size + n_new)

        # Online K=4 Predictor + Kalman Filter (trained for BOTH methods so same-checkpoint OL vs +Filter is apples-to-apples)
        K = 4
        def pred_loss_fn(p_params):
            loss, wsum = 0.0, 0.0
            for st_i in range(chunk_len - K):
                sh = n_s_seq[st_i]
                al = jnp.ones((num_envs,), dtype=jnp.float32)
                for h in range(K):
                    sh = jnp.clip(pred_model.apply(p_params, sh, acts[st_i + h]), -5.0, 5.0)
                    al = al * (1.0 - dones[st_i + h])
                    w = (0.85 ** h) * al
                    loss = loss + jnp.sum(w * jnp.mean(jnp.square(sh - n_ns_seq[st_i + h]), axis=-1))
                    wsum = wsum + jnp.sum(w) + 1e-6
            return loss / wsum

        for _ in range(2):
            p_grads = jax.grad(pred_loss_fn)(pred_params)
            p_upd, pred_opt = pred_tx.update(p_grads, pred_opt, pred_params)
            pred_params = optax.apply_updates(pred_params, p_upd)

        rng, r_sig, r_eps = jax.random.split(rng, 3)
        sig_choices = jnp.array([0.0, 0.03, 0.06, 0.10], dtype=jnp.float32)
        sig_env = sig_choices[jax.random.randint(r_sig, (num_envs,), 0, 4)]
        noisy_seq = jnp.clip(n_s_seq + sig_env[None, :, None] * jax.random.normal(r_eps, n_s_seq.shape), -5.0, 5.0)
        p_sg = jax.lax.stop_gradient(pred_params)

        def filt_loss_fn(f_params):
            def fscan(prev_bar, tinp):
                sn, a_prev, d_prev = tinp
                pr = jnp.clip(pred_model.apply(p_sg, prev_bar, a_prev), -5.0, 5.0)
                bs, _ = filt_model.apply(f_params, pr, sn)
                bs = jnp.where(d_prev[:, None] > 0.5, sn, bs)
                return bs, bs
            _, rest = jax.lax.scan(fscan, noisy_seq[0], (noisy_seq[1:], acts[:-1], dones[:-1]))
            bar_seq = jnp.concatenate([noisy_seq[0:1], rest], axis=0)
            return jnp.mean(jnp.square(bar_seq[2:] - n_s_seq[2:]))

        for _ in range(2):
            f_grads = jax.grad(filt_loss_fn)(filt_params)
            f_upd, filt_opt = filt_tx.update(f_grads, filt_opt, filt_params)
            filt_params = optax.apply_updates(filt_params, f_upd)

        # TD3 updates
        p_sg_td3 = jax.lax.stop_gradient(pred_params)
        def td3_update(carry, step_i):
            ap, at, ao, cp, ct, co, r = carry
            r, r_idx, r_noise, r_sp = jax.random.split(r, 4)
            b_idx = jax.random.randint(r_idx, (batch_size,), 0, jnp.maximum(1, buf_size))
            bx, ba, br, bnx, bd = buf_x[b_idx], buf_a[b_idx], buf_r[b_idx], buf_nx[b_idx], buf_d[b_idx]

            na = actor_model.apply(at, bnx)
            noise = jnp.clip(0.2 * jax.random.normal(r_noise, na.shape), -0.5, 0.5)
            na = jnp.clip(na + noise, -1.0, 1.0)
            tq1, tq2 = critic_model.apply(ct, bnx, na)
            target_q = jax.lax.stop_gradient(br + 0.99 * (1.0 - bd) * jnp.minimum(tq1, tq2))

            def critic_loss_fn(c_p):
                q1, q2 = critic_model.apply(c_p, bx, ba)
                return jnp.mean(jnp.square(q1 - target_q)) + jnp.mean(jnp.square(q2 - target_q))

            c_grads = jax.grad(critic_loss_fn)(cp)
            c_upd, co = critic_tx.update(c_grads, co, cp)
            cp = optax.apply_updates(cp, c_upd)

            bx_pert = bx + 0.05 * jax.random.normal(r_sp, bx.shape)

            def do_actor(args):
                ap_, at_, ao_, ct_ = args
                def actor_loss_fn(a_p):
                    pa = actor_model.apply(a_p, bx)
                    q1, _ = critic_model.apply(cp, bx, pa)
                    pa_next = actor_model.apply(a_p, bnx)
                    pa_pert = actor_model.apply(a_p, bx_pert)
                    l_temp = jnp.mean((1.0 - bd) * jnp.sum(jnp.square(pa - pa_next), axis=-1))
                    l_spat = jnp.mean(jnp.sum(jnp.square(pa - pa_pert), axis=-1))
                    loss = -jnp.mean(q1) + caps_t * l_temp + caps_s * l_spat
                    if lambda_c > 0.0:
                        nx_pred = jnp.clip(pred_model.apply(p_sg_td3, bx, ba), -5.0, 5.0)
                        pa_pred = actor_model.apply(a_p, nx_pred)
                        l_couple = jnp.mean((1.0 - bd) * jnp.sum(jnp.square(pa_pred - pa_next), axis=-1))
                        loss = loss + lambda_c * l_couple
                    return loss

                a_grads = jax.grad(actor_loss_fn)(ap_)
                a_upd, ao_ = actor_tx.update(a_grads, ao_, ap_)
                ap_ = optax.apply_updates(ap_, a_upd)
                tau = 0.005
                at_ = jax.tree_util.tree_map(lambda t, p: (1.0 - tau) * t + tau * p, at_, ap_)
                ct_ = jax.tree_util.tree_map(lambda t, p: (1.0 - tau) * t + tau * p, ct_, cp)
                return ap_, at_, ao_, ct_

            ap, at, ao, ct = jax.lax.cond(
                (step_i % 2) == 0, do_actor, lambda args: args, (ap, at, ao, ct)
            )
            return (ap, at, ao, cp, ct, co, r), None

        (actor_params, actor_targ, actor_opt, critic_params, critic_targ, critic_opt, rng), _ = jax.lax.scan(
            td3_update,
            (actor_params, actor_targ, actor_opt, critic_params, critic_targ, critic_opt, rng),
            jnp.arange(grad_steps_per_chunk),
        )
        return (
            env_state, buf_x, buf_a, buf_r, buf_nx, buf_d, buf_ptr, buf_size,
            actor_params, actor_targ, actor_opt, critic_params, critic_targ, critic_opt,
            pred_params, pred_opt, filt_params, filt_opt, norm_stats, rng, jnp.mean(rews),
        )

    t0 = time.time()
    rew_curve = []
    for ci in range(num_chunks):
        (
            env_state, buf_x, buf_a, buf_r, buf_nx, buf_d, buf_ptr, buf_size,
            actor_params, actor_targ, actor_opt, critic_params, critic_targ, critic_opt,
            pred_params, pred_opt, filt_params, filt_opt, norm_stats, key, mr,
        ) = chunk_step(
            env_state, buf_x, buf_a, buf_r, buf_nx, buf_d, buf_ptr, buf_size,
            actor_params, actor_targ, actor_opt, critic_params, critic_targ, critic_opt,
            pred_params, pred_opt, filt_params, filt_opt, norm_stats, key, jnp.int32(ci),
        )
        if (ci + 1) % max(1, num_chunks // 20) == 0 or ci == num_chunks - 1:
            rew_curve.append(round(float(mr), 4))

    return {
        "train_sec": round(time.time() - t0, 1),
        "rew_curve_20": rew_curve,
        "actor_model": actor_model,
        "actor_params": actor_params,
        "pred_model": pred_model,
        "pred_params": pred_params,
        "filt_model": filt_model,
        "filt_params": filt_params,
        "norm_stats": norm_stats,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
    }


# ---------------------------------------------------------------------------
# Block 4 (Priority #7): Inference Latency, Memory, and Control Frequency Benchmark
# ---------------------------------------------------------------------------

def count_params(pytree) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(pytree)))


def param_mb(pytree) -> float:
    return round(sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(pytree)) / (1024 * 1024), 4)


def benchmark_inference(obs_dim: int, act_dim: int, env_label: str, n_warmup: int = 50, n_iters: int = 500) -> Dict[str, Any]:
    out = {}
    devices_to_test = []
    gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
    if gpu_devs:
        devices_to_test.append(("gpu", gpu_devs[0]))
    try:
        cpu_devs = jax.devices("cpu")
        if cpu_devs:
            devices_to_test.append(("cpu", cpu_devs[0]))
    except Exception:
        pass

    rng = jax.random.PRNGKey(42)
    ac = ActorCritic(act_dim=act_dim)
    ab_in_dim = obs_dim + 5 * act_dim + 6
    ac_ab = ActorCritic(act_dim=act_dim)
    gru = GRUDelayPolicy(act_dim=act_dim)
    pred = ResidualDynamicsPredictor(obs_dim=obs_dim)
    filt = KalmanBeliefFilter(obs_dim=obs_dim)

    p_ac = ac.init(rng, jnp.zeros((1, obs_dim)))
    p_ab = ac_ab.init(rng, jnp.zeros((1, ab_in_dim)))
    p_gru = gru.init(rng, jnp.zeros((1, 256)), jnp.zeros((1, obs_dim)))
    p_pred = pred.init(rng, jnp.zeros((1, obs_dim)), jnp.zeros((1, act_dim)))
    p_filt = filt.init(rng, jnp.zeros((1, obs_dim)), jnp.zeros((1, obs_dim)))

    for dev_label, dev in devices_to_test:
        dev_res = {}
        x_obs = jax.device_put(jnp.ones((1, obs_dim), dtype=jnp.float32), dev)
        x_ab = jax.device_put(jnp.ones((1, ab_in_dim), dtype=jnp.float32), dev)
        x_gru_h = jax.device_put(jnp.zeros((1, 256), dtype=jnp.float32), dev)
        x_abuf = jax.device_put(jnp.ones((1, 4, act_dim), dtype=jnp.float32), dev)
        x_aprev = jax.device_put(jnp.ones((1, act_dim), dtype=jnp.float32), dev)

        pa = jax.device_put(p_ac, dev)
        pab = jax.device_put(p_ab, dev)
        pg = jax.device_put(p_gru, dev)
        pp = jax.device_put(p_pred, dev)
        pf = jax.device_put(p_filt, dev)

        @jax.jit
        def fn_vanilla(p, x):
            m, _, _ = ac.apply(p, x)
            return jnp.clip(m, -1.0, 1.0)

        @jax.jit
        def fn_ab(p, x):
            m, _, _ = ac_ab.apply(p, x)
            return jnp.clip(m, -1.0, 1.0)

        @jax.jit
        def fn_gru(p, h, x):
            nh, m = gru.apply(p, h, x)
            return nh, jnp.clip(m, -1.0, 1.0)

        @jax.jit
        def fn_nsp_ol(p_a, p_p, x, ab):
            s = x
            for i in range(4):
                s = jnp.clip(pred.apply(p_p, s, ab[:, i, :]), -5.0, 5.0)
            m, _, _ = ac.apply(p_a, s)
            return jnp.clip(m, -1.0, 1.0)

        @jax.jit
        def fn_nsp_filt(p_a, p_p, p_f, bar_s, x, a_prev, ab):
            pr = jnp.clip(pred.apply(p_p, bar_s, a_prev), -5.0, 5.0)
            fs, _ = filt.apply(p_f, pr, x)
            s = fs
            for i in range(4):
                s = jnp.clip(pred.apply(p_p, s, ab[:, i, :]), -5.0, 5.0)
            m, _, _ = ac.apply(p_a, s)
            return fs, jnp.clip(m, -1.0, 1.0)

        specs = [
            ("Vanilla PPO", lambda: fn_vanilla(pa, x_obs), count_params(pa), param_mb(pa)),
            ("AB-PPO (H=5)", lambda: fn_ab(pab, x_ab), count_params(pab), param_mb(pab)),
            ("GRU-Delay", lambda: fn_gru(pg, x_gru_h, x_obs), count_params(pg), param_mb(pg)),
            ("PC-NSP (OL, K=4)", lambda: fn_nsp_ol(pa, pp, x_obs, x_abuf), count_params((pa, pp)), param_mb((pa, pp))),
            ("Coupled-NSP (OL, K=4)", lambda: fn_nsp_ol(pa, pp, x_obs, x_abuf), count_params((pa, pp)), param_mb((pa, pp))),
            ("Coupled-NSP + Filter (K=4)", lambda: fn_nsp_filt(pa, pp, pf, x_obs, x_obs, x_aprev, x_abuf), count_params((pa, pp, pf)), param_mb((pa, pp, pf))),
        ]

        for name, call, n_par, p_mb in specs:
            for _ in range(n_warmup):
                y = call()
                jax.block_until_ready(y)
            times_ms = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                y = call()
                jax.block_until_ready(y)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times_ms)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            p99 = float(np.percentile(arr, 99))
            mem_stats = {}
            if dev_label == "gpu":
                try:
                    ms = dev.memory_stats()
                    if ms:
                        mem_stats["peak_gpu_mb"] = round(ms.get("peak_bytes_in_use", 0) / (1024 * 1024), 2)
                except Exception:
                    pass
            dev_res[name] = {
                "p50_ms": round(p50, 4),
                "p95_ms": round(p95, 4),
                "p99_ms": round(p99, 4),
                "max_hz": round(1000.0 / max(p50, 1e-6), 1),
                "params": n_par,
                "param_mb": p_mb,
                **mem_stats,
            }
        out[dev_label] = dev_res
    return {"env_label": env_label, "obs_dim": obs_dim, "act_dim": act_dim, "devices": out}


# ---------------------------------------------------------------------------
# Main Runner with Incremental Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(path: str, payload: Dict[str, Any]):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=str, default="core,sweep,td3,latency")
    parser.add_argument("--envs", type=str, default="ant,halfcheetah,hopper,walker2d,humanoid")
    parser.add_argument("--td3-envs", type=str, default="ant,halfcheetah,hopper")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--sweep-seeds", type=str, default="0,1,2")
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--td3-steps", type=int, default=2_000_000)
    parser.add_argument("--out", type=str, default="results_v5.json")
    args = parser.parse_args()

    blocks = {b.strip() for b in args.blocks.split(",") if b.strip()}
    env_list = [e.strip() for e in args.envs.split(",") if e.strip()]
    td3_envs = [e.strip() for e in args.td3_envs.split(",") if e.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sweep_seeds = [int(s.strip()) for s in args.sweep_seeds.split(",") if s.strip()]

    payload: Dict[str, Any] = {
        "meta": {
            "blocks": sorted(blocks),
            "envs": env_list,
            "td3_envs": td3_envs,
            "seeds": seeds,
            "sweep_seeds": sweep_seeds,
            "steps_scale": args.steps_scale,
            "jax_devices": [str(d) for d in jax.devices()],
        },
        "core_runs": [],
        "sweep_runs": [],
        "td3_runs": [],
        "latency_benchmarks": [],
    }
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                old = json.load(f)
            for k in ("core_runs", "sweep_runs", "td3_runs", "latency_benchmarks"):
                if k in old:
                    payload[k] = old[k]
            print(f"Resumed from {args.out}: core={len(payload['core_runs'])}, sweep={len(payload['sweep_runs'])}, td3={len(payload['td3_runs'])}", flush=True)
        except Exception as e:
            print(f"[warn] Could not resume {args.out}: {e}", flush=True)

    t_all = time.time()

    # -----------------------------------------------------------------------
    # BLOCK 1: Priority #1 (Matched Raw vs Norm Noise) + Priority #6 (Delay Error)
    # -----------------------------------------------------------------------
    if "core" in blocks:
        done_core = {(r["env"], r["method"], r["seed"]) for r in payload["core_runs"]}
        core_specs = [
            # (name, caps_t, caps_s, lambda_c, use_predictor, train_filter)
            ("vanilla_ppo",    0.00, 0.00, 0.00, False, False),
            ("pc_nsp_base",    0.15, 0.10, 0.00, True,  False),
            ("pc_nsp_matched", 0.15, 0.20, 0.00, True,  False),
            ("coupled_nsp",    0.15, 0.10, 0.20, True,  True),
        ]
        for env_name in env_list:
            cfg = dict(ENV_CONFIGS[env_name])
            cfg["steps"] = int(cfg["steps"] * args.steps_scale)
            for m_name, ct, cs, lc, u_pred, t_filt in core_specs:
                for sd in seeds:
                    if m_name == "coupled_nsp":
                        if (env_name, "coupled_ol", sd) in done_core and (env_name, "coupled_filter", sd) in done_core:
                            continue
                    elif (env_name, m_name, sd) in done_core:
                        continue

                    print(f"\n[CORE] {env_name} | {m_name} | seed={sd} ({cfg['steps']:,} steps)", flush=True)
                    tr = train_ppo_v5(env_name, sd, cfg, ct, cs, lc, u_pred, t_filt)

                    if m_name == "coupled_nsp":
                        # Evaluate EXACT SAME CHECKPOINT both Open-Loop and + Filter
                        ev_ol = evaluate_full_battery(env_name, cfg["backend"], tr, "ppo", True, False, sd, include_p6=True)
                        ev_fi = evaluate_full_battery(env_name, cfg["backend"], tr, "ppo", True, True, sd, include_p6=True)
                        for sub_name, ev in [("coupled_ol", ev_ol), ("coupled_filter", ev_fi)]:
                            payload["core_runs"].append({
                                "env": env_name, "method": sub_name, "checkpoint_method": "coupled_nsp",
                                "seed": sd, "lambda_c": lc, "caps_s": cs, "caps_t": ct,
                                "train_sec": tr["train_sec"], "final_pred_loss": tr["final_pred_loss"],
                                "eval": ev,
                            })
                            done_core.add((env_name, sub_name, sd))
                        print(
                            f"  done {tr['train_sec']}s | OL d0={ev_ol['d0']['mean_return']:.0f} d4={ev_ol['d4']['mean_return']:.0f} "
                            f"raw05={ev_ol['raw_noise_0.05_d4']['mean_return']:.0f} norm05={ev_ol['norm_noise_0.05_d4']['mean_return']:.0f} | "
                            f"FILT d4={ev_fi['d4']['mean_return']:.0f} raw05={ev_fi['raw_noise_0.05_d4']['mean_return']:.0f} "
                            f"norm05={ev_fi['norm_noise_0.05_d4']['mean_return']:.0f}",
                            flush=True,
                        )
                    else:
                        ev = evaluate_full_battery(env_name, cfg["backend"], tr, "ppo", u_pred, False, sd, include_p6=True)
                        payload["core_runs"].append({
                            "env": env_name, "method": m_name, "checkpoint_method": m_name,
                            "seed": sd, "lambda_c": lc, "caps_s": cs, "caps_t": ct,
                            "train_sec": tr["train_sec"], "final_pred_loss": tr["final_pred_loss"],
                            "eval": ev,
                        })
                        done_core.add((env_name, m_name, sd))
                        print(
                            f"  done {tr['train_sec']}s | d0={ev['d0']['mean_return']:.0f} d4={ev['d4']['mean_return']:.0f} "
                            f"raw05={ev['raw_noise_0.05_d4']['mean_return']:.0f} norm05={ev['norm_noise_0.05_d4']['mean_return']:.0f}",
                            flush=True,
                        )
                    save_checkpoint(args.out, payload)
                    del tr
                    gc.collect()

    # -----------------------------------------------------------------------
    # BLOCK 2: Priority #5 — Coupling-Weight lambda_c Sweep
    # (lambda_c=0.0 and 0.20 already in core_runs; train 0.025, 0.05, 0.10, 0.40)
    # -----------------------------------------------------------------------
    if "sweep" in blocks:
        done_sweep = {(r["env"], round(float(r["lambda_c"]), 4), r["seed"]) for r in payload["sweep_runs"]}
        sweep_lams = [0.025, 0.05, 0.10, 0.40]
        for env_name in env_list:
            cfg = dict(ENV_CONFIGS[env_name])
            cfg["steps"] = int(cfg["steps"] * args.steps_scale)
            for lc in sweep_lams:
                for sd in sweep_seeds:
                    if (env_name, round(lc, 4), sd) in done_sweep:
                        continue
                    print(f"\n[SWEEP] {env_name} | lambda_c={lc} | seed={sd}", flush=True)
                    tr = train_ppo_v5(env_name, sd, cfg, caps_t=0.15, caps_s=0.10, lambda_c=lc,
                                      use_predictor=True, train_filter=False)
                    ev = evaluate_sweep_battery(env_name, cfg["backend"], tr, sd)
                    payload["sweep_runs"].append({
                        "env": env_name, "lambda_c": lc, "seed": sd,
                        "train_sec": tr["train_sec"], "final_pred_loss": tr["final_pred_loss"],
                        "eval": ev,
                    })
                    done_sweep.add((env_name, round(lc, 4), sd))
                    print(
                        f"  done {tr['train_sec']}s | d0={ev['d0']['mean_return']:.0f} d4={ev['d4']['mean_return']:.0f} "
                        f"g1.25={ev['g1.25_d4']['mean_return']:.0f} norm05={ev['norm_noise_0.05_d4']['mean_return']:.0f}",
                        flush=True,
                    )
                    save_checkpoint(args.out, payload)
                    del tr
                    gc.collect()

    # -----------------------------------------------------------------------
    # BLOCK 3: Same-Checkpoint TD3 Confounding Ablation
    # -----------------------------------------------------------------------
    if "td3" in blocks:
        done_td3 = {(r["env"], r["method"], r["seed"]) for r in payload["td3_runs"]}
        for env_name in td3_envs:
            for base_m in ["td3_pc_nsp", "td3_coupled"]:
                for sd in seeds:
                    if (env_name, f"{base_m}_ol", sd) in done_td3 and (env_name, f"{base_m}_filter", sd) in done_td3:
                        continue
                    print(f"\n[TD3] {env_name} | {base_m} | seed={sd} ({args.td3_steps:,} steps)", flush=True)
                    tr = train_td3_v5(env_name, base_m, sd, total_steps=args.td3_steps)
                    ev_ol = evaluate_full_battery(env_name, "spring", tr, "td3", True, False, sd, include_p6=False)
                    ev_fi = evaluate_full_battery(env_name, "spring", tr, "td3", True, True, sd, include_p6=False)
                    for sub_name, ev in [(f"{base_m}_ol", ev_ol), (f"{base_m}_filter", ev_fi)]:
                        payload["td3_runs"].append({
                            "env": env_name, "method": sub_name, "checkpoint_method": base_m,
                            "seed": sd, "train_sec": tr["train_sec"], "eval": ev,
                        })
                        done_td3.add((env_name, sub_name, sd))
                    print(
                        f"  done {tr['train_sec']}s | OL d0={ev_ol['d0']['mean_return']:.0f} d4={ev_ol['d4']['mean_return']:.0f} "
                        f"norm05={ev_ol['norm_noise_0.05_d4']['mean_return']:.0f} | "
                        f"FILT d4={ev_fi['d4']['mean_return']:.0f} norm05={ev_fi['norm_noise_0.05_d4']['mean_return']:.0f}",
                        flush=True,
                    )
                    save_checkpoint(args.out, payload)
                    del tr
                    gc.collect()

    # -----------------------------------------------------------------------
    # BLOCK 4: Priority #7 — Inference Latency, Memory, and Control Frequency
    # -----------------------------------------------------------------------
    if "latency" in blocks and not payload["latency_benchmarks"]:
        print("\n[LATENCY] Benchmarking inference latency & memory (GPU + CPU)...", flush=True)
        for label, odim, adim in [("ant", 27, 8), ("humanoid", 244, 17)]:
            bm = benchmark_inference(odim, adim, label)
            payload["latency_benchmarks"].append(bm)
            print(f"  {label}: {json.dumps(bm['devices'].get('gpu', {}), indent=None)[:220]}...", flush=True)
        save_checkpoint(args.out, payload)

    print(f"\nALL DONE in {(time.time() - t_all) / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
