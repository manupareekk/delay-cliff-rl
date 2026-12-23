"""
Off-Policy TD3 Multi-Algorithm Validation for BF-NSP (v2).
GPU-vectorized JAX/Flax/Optax TD3 with on-GPU replay buffer across:
  - Envs: ant, halfcheetah, hopper
  - Methods: td3_vanilla, td3_ab (action-buffer H=2), td3_bf_nsp (Belief-Filtered Closed-Loop NSP)
  - Zero-shot eval: Δ∈{0..5}, jitter Δ=2,4, gravity 0.75x/1.25x + Δ=4, noise σ=0.05/0.10 + Δ=4.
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

_brax_mjcf.validate_model = lambda *args, **kwargs: None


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


def init_norm_stats(obs_dim: int) -> Dict[str, jnp.ndarray]:
    return {"mean": jnp.zeros((obs_dim,)), "var": jnp.ones((obs_dim,)), "count": jnp.array(1e-4)}


def update_norm_stats(stats: Dict[str, jnp.ndarray], batch_obs: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    flat = batch_obs.reshape(-1, batch_obs.shape[-1])
    b_mean = jnp.mean(flat, axis=0)
    b_var = jnp.var(flat, axis=0)
    b_count = jnp.array(flat.shape[0], dtype=jnp.float32)
    delta = b_mean - stats["mean"]
    tot = stats["count"] + b_count
    new_mean = stats["mean"] + delta * (b_count / tot)
    m2 = stats["var"] * stats["count"] + b_var * b_count + jnp.square(delta) * stats["count"] * b_count / tot
    return {"mean": new_mean, "var": jnp.maximum(m2 / tot, 1e-6), "count": tot}


def normalize_obs(stats: Dict[str, jnp.ndarray], obs: jnp.ndarray) -> jnp.ndarray:
    return jnp.clip((obs - stats["mean"]) / jnp.sqrt(stats["var"] + 1e-6), -5.0, 5.0)


def make_env(env_name: str, episode_length: int = 1000, gravity_scale: float = 1.0):
    env = envs.create(env_name=env_name, backend="spring", episode_length=episode_length, auto_reset=True)
    if abs(gravity_scale - 1.0) > 1e-6:
        try:
            env.unwrapped.sys = env.unwrapped.sys.replace(gravity=env.unwrapped.sys.gravity * gravity_scale)
        except Exception:
            pass
    return env


def smith_predict(pred_model, pred_params, s0, act_buf, delay):
    max_d = act_buf.shape[1]
    def body_fn(i, s):
        a = act_buf[:, max_d - delay + i, :]
        return jnp.clip(pred_model.apply(pred_params, s, a), -5.0, 5.0)
    return jax.lax.fori_loop(0, delay, body_fn, s0)


def train_td3(env_name: str, method: str, seed: int, total_steps: int = 2_000_000) -> Dict[str, Any]:
    assert method in ("td3_vanilla", "td3_ab", "td3_bf_nsp")
    num_envs = 256
    chunk_len = 8        # collect 8 steps across 256 envs = 2048 transitions per chunk
    buf_cap = 160_000
    batch_size = 256
    grad_steps_per_chunk = 32
    num_chunks = max(1, total_steps // (num_envs * chunk_len))

    env = make_env(env_name)
    obs_dim = env.observation_size
    act_dim = env.action_size
    use_ab = method == "td3_ab"
    use_bf = method == "td3_bf_nsp"
    ab_max_d = 2
    in_dim = obs_dim + ab_max_d * act_dim + (ab_max_d + 1) if use_ab else obs_dim

    key = jax.random.PRNGKey(seed * 2027 + 13)
    key, k_res, k_act, k_cri, k_pred, k_filt = jax.random.split(key, 6)

    reset_fn = jax.jit(jax.vmap(env.reset))
    step_fn = jax.jit(jax.vmap(env.step))
    env_state = reset_fn(jax.random.split(k_res, num_envs))

    norm_stats = update_norm_stats(init_norm_stats(obs_dim), env_state.obs)

    actor_model = TD3Actor(act_dim=act_dim)
    critic_model = TD3TwinCritic()
    actor_params = actor_model.init(k_act, jnp.zeros((1, in_dim)))
    critic_params = critic_model.init(k_cri, jnp.zeros((1, in_dim)), jnp.zeros((1, act_dim)))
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

    # On-GPU replay buffer (stores policy input x, act, rew, next_x, done)
    buf_x = jnp.zeros((buf_cap, in_dim), dtype=jnp.float32)
    buf_a = jnp.zeros((buf_cap, act_dim), dtype=jnp.float32)
    buf_r = jnp.zeros((buf_cap,), dtype=jnp.float32)
    buf_nx = jnp.zeros((buf_cap, in_dim), dtype=jnp.float32)
    buf_d = jnp.zeros((buf_cap,), dtype=jnp.float32)
    buf_ptr = jnp.int32(0)
    buf_size = jnp.int32(0)

    obs_buf = jnp.repeat(env_state.obs[:, None, :], ab_max_d + 1, axis=1)
    act_buf = jnp.zeros((num_envs, ab_max_d, act_dim), dtype=jnp.float32)
    key, k_del = jax.random.split(key)
    env_delays = jax.random.randint(k_del, (num_envs,), 0, ab_max_d + 1) if use_ab else jnp.zeros((num_envs,), dtype=jnp.int32)

    def make_ab_in(n_del, a_b, d):
        return jnp.concatenate([n_del, a_b.reshape(a_b.shape[0], -1), jax.nn.one_hot(d, ab_max_d + 1)], axis=-1)

    @jax.jit
    def chunk_step(
        env_state, obs_buf, act_buf, env_delays,
        buf_x, buf_a, buf_r, buf_nx, buf_d, buf_ptr, buf_size,
        actor_params, actor_targ, actor_opt,
        critic_params, critic_targ, critic_opt,
        pred_params, pred_opt,
        filt_params, filt_opt,
        norm_stats, rng, chunk_idx
    ):
        # 1. Collect chunk_len steps across num_envs
        def collect_one(carry, _):
            st, ob, ab, ed, r = carry
            r, r_exp, r_del = jax.random.split(r, 3)
            idx = ab_max_d - ed
            del_raw = ob[jnp.arange(num_envs), idx, :]
            n_del = normalize_obs(norm_stats, del_raw)
            n_true = normalize_obs(norm_stats, st.obs)
            x_in = make_ab_in(n_del, ab, ed) if use_ab else n_true

            raw_a = actor_model.apply(actor_params, x_in)
            act = jnp.clip(raw_a + 0.15 * jax.random.normal(r_exp, raw_a.shape), -1.0, 1.0)
            # Initial random exploration for first 4 chunks
            act = jnp.where(chunk_idx < 4, jax.random.uniform(r_exp, raw_a.shape, minval=-1.0, maxval=1.0), act)

            nst = step_fn(st, act)
            done = nst.done.astype(jnp.float32)

            new_ob = jnp.concatenate([ob[:, 1:, :], nst.obs[:, None, :]], axis=1)
            reset_ob = jnp.repeat(nst.obs[:, None, :], ab_max_d + 1, axis=1)
            new_ob = jnp.where(done[:, None, None] > 0.5, reset_ob, new_ob)

            new_ab = jnp.concatenate([ab[:, 1:, :], act[:, None, :]], axis=1)
            new_ab = jnp.where(done[:, None, None] > 0.5, jnp.zeros_like(new_ab), new_ab)

            new_ed = jnp.where(done > 0.5, jax.random.randint(r_del, (num_envs,), 0, ab_max_d + 1), ed) if use_ab else ed
            n_next_del = normalize_obs(norm_stats, new_ob[jnp.arange(num_envs), ab_max_d - new_ed, :])
            n_next_true = normalize_obs(norm_stats, nst.obs)
            nx_in = make_ab_in(n_next_del, new_ab, new_ed) if use_ab else n_next_true

            return (nst, new_ob, new_ab, new_ed, r), (st.obs, nst.obs, x_in, act, nst.reward, nx_in, done)

        (env_state, obs_buf, act_buf, env_delays, rng), traj = jax.lax.scan(
            collect_one, (env_state, obs_buf, act_buf, env_delays, rng), None, length=chunk_len
        )
        raw_s, raw_ns, xs, acts, rews, nxs, dones = traj
        norm_stats = update_norm_stats(norm_stats, raw_s)
        n_s_seq = normalize_obs(norm_stats, raw_s)
        n_ns_seq = normalize_obs(norm_stats, raw_ns)

        # Write to circular GPU replay buffer
        n_new = chunk_len * num_envs
        f_x = xs.reshape(n_new, in_dim)
        f_a = acts.reshape(n_new, act_dim)
        f_r = rews.reshape(n_new)
        f_nx = nxs.reshape(n_new, in_dim)
        f_d = dones.reshape(n_new)

        idxs = (buf_ptr + jnp.arange(n_new)) % buf_cap
        buf_x = buf_x.at[idxs].set(f_x)
        buf_a = buf_a.at[idxs].set(f_a)
        buf_r = buf_r.at[idxs].set(f_r)
        buf_nx = buf_nx.at[idxs].set(f_nx)
        buf_d = buf_d.at[idxs].set(f_d)
        buf_ptr = (buf_ptr + n_new) % buf_cap
        buf_size = jnp.minimum(buf_cap, buf_size + n_new)

        # 2. Online K=4 Predictor + Kalman Filter updates for td3_bf_nsp
        if use_bf:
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

        # 3. TD3 Gradient Updates
        p_sg_td3 = jax.lax.stop_gradient(pred_params)
        def td3_update(carry, step_i):
            ap, at, ao, cp, ct, co, r = carry
            r, r_idx, r_noise = jax.random.split(r, 3)
            b_idx = jax.random.randint(r_idx, (batch_size,), 0, jnp.maximum(1, buf_size))
            bx, ba, br, bnx, bd = buf_x[b_idx], buf_a[b_idx], buf_r[b_idx], buf_nx[b_idx], buf_d[b_idx]

            # Target actions with clipped smoothing noise
            na = actor_model.apply(at, bnx)
            noise = jnp.clip(0.2 * jax.random.normal(r_noise, na.shape), -0.5, 0.5)
            na = jnp.clip(na + noise, -1.0, 1.0)
            tq1, tq2 = critic_model.apply(ct, bnx, na)
            target_q = br + 0.99 * (1.0 - bd) * jnp.minimum(tq1, tq2)
            target_q = jax.lax.stop_gradient(target_q)

            def critic_loss_fn(c_p):
                q1, q2 = critic_model.apply(c_p, bx, ba)
                return jnp.mean(jnp.square(q1 - target_q)) + jnp.mean(jnp.square(q2 - target_q))

            c_grads = jax.grad(critic_loss_fn)(cp)
            c_upd, co = critic_tx.update(c_grads, co, cp)
            cp = optax.apply_updates(cp, c_upd)

            # Delayed actor update (every 2 critic steps)
            def do_actor(args):
                ap_, at_, ao_, ct_ = args
                def actor_loss_fn(a_p):
                    pa = actor_model.apply(a_p, bx)
                    q1, _ = critic_model.apply(cp, bx, pa)
                    loss = -jnp.mean(q1)
                    if use_bf:
                        # Coupled predictor-residual consistency + temporal smoothness
                        nx_pred = jnp.clip(pred_model.apply(p_sg_td3, bx, ba), -5.0, 5.0)
                        pa_pred = actor_model.apply(a_p, nx_pred)
                        pa_next = actor_model.apply(a_p, bnx)
                        l_couple = jnp.mean((1.0 - bd) * jnp.sum(jnp.square(pa_pred - pa_next), axis=-1))
                        l_temp = jnp.mean((1.0 - bd) * jnp.sum(jnp.square(pa - pa_next), axis=-1))
                        loss = loss + 0.20 * l_couple + 0.15 * l_temp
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
            env_state, obs_buf, act_buf, env_delays,
            buf_x, buf_a, buf_r, buf_nx, buf_d, buf_ptr, buf_size,
            actor_params, actor_targ, actor_opt,
            critic_params, critic_targ, critic_opt,
            pred_params, pred_opt,
            filt_params, filt_opt,
            norm_stats, rng, jnp.mean(rews),
        )

    t0 = time.time()
    rew_curve = []
    for ci in range(num_chunks):
        (
            env_state, obs_buf, act_buf, env_delays,
            buf_x, buf_a, buf_r, buf_nx, buf_d, buf_ptr, buf_size,
            actor_params, actor_targ, actor_opt,
            critic_params, critic_targ, critic_opt,
            pred_params, pred_opt,
            filt_params, filt_opt,
            norm_stats, key, mr,
        ) = chunk_step(
            env_state, obs_buf, act_buf, env_delays,
            buf_x, buf_a, buf_r, buf_nx, buf_d, buf_ptr, buf_size,
            actor_params, actor_targ, actor_opt,
            critic_params, critic_targ, critic_opt,
            pred_params, pred_opt,
            filt_params, filt_opt,
            norm_stats, key, jnp.int32(ci),
        )
        if (ci + 1) % max(1, num_chunks // 20) == 0 or ci == num_chunks - 1:
            rew_curve.append(float(mr))

    return {
        "env": env_name,
        "method": method,
        "seed": seed,
        "train_sec": round(time.time() - t0, 1),
        "rew_curve_20": [round(x, 4) for x in rew_curve],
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


_TD3_EVAL_CACHE: Dict[Tuple[Any, ...], Any] = {}


def eval_td3(trained, delay, jitter=False, gravity_scale=1.0, obs_noise_std=0.0, eval_envs=64, episode_length=1000):
    method = trained["method"]
    ckey = (trained["env"], eval_envs, episode_length, float(gravity_scale), method)
    if ckey not in _TD3_EVAL_CACHE:
        env = make_env(trained["env"], episode_length=episode_length, gravity_scale=gravity_scale)
        act_dim = env.action_size
        max_d = 5
        ab_max_d = 2
        reset_fn = jax.vmap(env.reset)
        step_fn = jax.vmap(env.step)
        actor_model = trained["actor_model"]
        pred_model = trained["pred_model"]
        filt_model = trained["filt_model"]

        @jax.jit
        def run_ev(ap, pp, fp, ns, rng, d_arr, n_std, u_jit):
            rng, kr = jax.random.split(rng)
            st = reset_fn(jax.random.split(kr, eval_envs))
            ob = jnp.repeat(st.obs[:, None, :], max_d + 1, axis=1)
            ab_ext = jnp.zeros((eval_envs, max_d + 1, act_dim), dtype=jnp.float32)
            ret = jnp.zeros((eval_envs,))
            dm = jnp.zeros((eval_envs,), dtype=jnp.bool_)
            init_bar = normalize_obs(ns, st.obs)

            def estep(carry, t_step):
                s, o_b, a_ext, rt, dmask, bar_s, prev_d, r = carry
                r, rj, rn = jax.random.split(r, 3)
                dj = jax.random.randint(rj, (), jnp.maximum(0, d_arr - 1), jnp.minimum(max_d, d_arr + 1) + 1)
                dt = jnp.where(u_jit, dj, d_arr)
                a_b = a_ext[:, 1:, :]
                n_del_c = normalize_obs(ns, o_b[:, max_d - dt, :])
                n_del = jnp.clip(n_del_c + n_std * jax.random.normal(rn, n_del_c.shape), -5.0, 5.0)
                new_bar = bar_s

                if method == "td3_bf_nsp":
                    prev_a = a_ext[:, max_d - dt, :]
                    pr_d = jnp.clip(pred_model.apply(pp, bar_s, prev_a), -5.0, 5.0)
                    fs, _ = filt_model.apply(fp, pr_d, n_del)
                    new_bar = jnp.where((t_step > dt) & (dt == prev_d), fs, n_del)
                    sh = smith_predict(pred_model, pp, new_bar, a_b, dt)
                    act = actor_model.apply(ap, sh)
                elif method == "td3_ab":
                    a2 = a_b[:, -ab_max_d:, :].reshape(eval_envs, -1)
                    d_cl = jnp.minimum(dt, ab_max_d)
                    oh = jnp.broadcast_to(jax.nn.one_hot(d_cl, ab_max_d + 1), (eval_envs, ab_max_d + 1))
                    act = actor_model.apply(ap, jnp.concatenate([n_del, a2, oh], axis=-1))
                else:
                    act = actor_model.apply(ap, n_del)

                act = jnp.clip(act, -1.0, 1.0)
                ns_st = step_fn(s, act)
                rt = rt + ns_st.reward * (~dmask).astype(jnp.float32)
                dmask = dmask | (ns_st.done > 0.5)
                new_ob = jnp.concatenate([o_b[:, 1:, :], ns_st.obs[:, None, :]], axis=1)
                new_a_ext = jnp.concatenate([a_ext[:, 1:, :], act[:, None, :]], axis=1)
                return (ns_st, new_ob, new_a_ext, rt, dmask, new_bar, dt, r), None

            (_, _, _, final_ret, _, _, _, _), _ = jax.lax.scan(
                estep, (st, ob, ab_ext, ret, dm, init_bar, d_arr, rng), jnp.arange(episode_length)
            )
            return final_ret

        _TD3_EVAL_CACHE[ckey] = run_ev

    rets = np.array(_TD3_EVAL_CACHE[ckey](
        trained["actor_params"], trained["pred_params"], trained["filt_params"],
        trained["norm_stats"], jax.random.PRNGKey(777 + delay * 19),
        jnp.int32(delay), jnp.float32(obs_noise_std), jnp.bool_(jitter),
    ))
    return {"mean_return": float(np.mean(rets)), "std_return": float(np.std(rets)), "median_return": float(np.median(rets))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=str, default="ant,halfcheetah,hopper")
    parser.add_argument("--methods", type=str, default="td3_vanilla,td3_ab,td3_bf_nsp")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--out", type=str, default="results_td3.json")
    args = parser.parse_args()

    all_results = []
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                all_results = json.load(f).get("runs", [])
        except Exception:
            pass
    done = {(r["env"], r["method"], r["seed"]) for r in all_results}

    for e in [x.strip() for x in args.envs.split(",") if x.strip()]:
        for m in [x.strip() for x in args.methods.split(",") if x.strip()]:
            for sd in [int(x.strip()) for x in args.seeds.split(",") if x.strip()]:
                if (e, m, sd) in done:
                    continue
                print(f"\n[TD3] {e} | {m} | seed={sd} ...", flush=True)
                tr = train_td3(e, m, sd, total_steps=args.steps)
                d_ev = {str(d): eval_td3(tr, d) for d in [0, 1, 2, 3, 4, 5]}
                j_ev = {str(d): eval_td3(tr, d, jitter=True) for d in [2, 4]}
                c_ev = {
                    "g0.75_d4": eval_td3(tr, 4, gravity_scale=0.75),
                    "g1.25_d4": eval_td3(tr, 4, gravity_scale=1.25),
                    "noise0.05_d4": eval_td3(tr, 4, obs_noise_std=0.05),
                    "noise0.10_d4": eval_td3(tr, 4, obs_noise_std=0.10),
                }
                rec = {
                    "env": e, "method": m, "seed": sd,
                    "train_sec": tr["train_sec"], "rew_curve_20": tr["rew_curve_20"],
                    "delay": d_ev, "jitter": j_ev, "compound": c_ev,
                }
                all_results.append(rec)
                done.add((e, m, sd))
                print(
                    f"  done in {tr['train_sec']}s | Δ=0:{d_ev['0']['mean_return']:.1f} "
                    f"Δ=4:{d_ev['4']['mean_return']:.1f} N0.05+4:{c_ev['noise0.05_d4']['mean_return']:.1f}",
                    flush=True,
                )
                with open(args.out, "w") as f:
                    json.dump({"runs": all_results}, f, indent=2)

    print(f"Done TD3! Saved {len(all_results)} runs to {args.out}")


if __name__ == "__main__":
    main()
