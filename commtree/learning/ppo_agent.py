"""PPO trainer supporting both Offline Counterfactual Tree-PPO and Online Rollout-PPO.

Modeled after InterMimic's ``learning/intermimic_agent.py`` and adapted for SAGE's discrete
3-action selective communication space:
  - ``mode="tree"``   : Uses DataTree's counterfactual leave-one-out advantages over ``rl_lam*.jsonl``
                        with ``stratified_batches`` (zero environment calls during training).
  - ``mode="online"`` : Collects multi-step rollouts in ``VecCommEnv`` (with GAE or critic-free GRPO)
                        and runs clipped PPO updates with KL & entropy regularization.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from ..config import build_router, build_task
from ..rl import VecCommEnv
from ..utils import ACTIONS, DEFAULT_MU, derive_seed, read_jsonl
from .common_agent import CommonCommAgent, compute_scheduled_lr, evaluate_policy_on_tree
from .datasets import RolloutBuffer, StepTransition, TreeRLDataset, resolve_data_paths
from .models import IDX_TO_ACTION


class PPOAgent(CommonCommAgent):
    algo_name = "ppo"

    def __init__(self, cfg: dict, policy=None, writer=None):
        ppo_cfg = cfg.get("ppo", {})
        self.mode = str(ppo_cfg.get("mode", "tree"))  # "tree" | "online"
        self.algo_name = f"{self.mode}_ppo"
        super().__init__(cfg, policy=policy, writer=writer)

        self.lam = float(cfg.get("lam", 0.05))
        self.mu = float(cfg.get("mu", DEFAULT_MU))
        self.clip_eps = float(ppo_cfg.get("clip_eps", 0.2))
        self.kl_coef = float(ppo_cfg.get("kl_coef", 0.02))
        self.ent_coef = float(ppo_cfg.get("ent_coef", 0.01))
        self.vf_coef = float(ppo_cfg.get("vf_coef", 0.5))
        self.target_kl = ppo_cfg.get("target_kl", 0.08)
        self.target_kl = float(self.target_kl) if self.target_kl is not None else None

        # Offline Tree-PPO settings
        self.surrogate = str(ppo_cfg.get("surrogate", "all_actions"))
        self.contrast_frac = tuple(ppo_cfg.get("contrast_frac", [0.3, 0.5]))
        self.use_behavior_logprobs = bool(ppo_cfg.get("use_behavior_logprobs", False))
        self.refresh_old_every = int(ppo_cfg.get("refresh_old_every", 0))

        # Online Rollout-PPO settings
        self.adv_mode = str(ppo_cfg.get("adv_mode", "gae"))  # "gae" | "grpo"
        self.gamma = float(ppo_cfg.get("gamma", 1.0))
        self.gae_lambda = float(ppo_cfg.get("gae_lambda", 0.95))
        self.ppo_epochs = int(ppo_cfg.get("ppo_epochs", 4))
        self.rollout_episodes = int(ppo_cfg.get("rollout_episodes", 24))
        self.group_size = int(ppo_cfg.get("group_size", 4))
        self.step_cost_shaping = bool(ppo_cfg.get("step_cost_shaping", True))

        data_cfg = cfg.get("data", {})
        self.paths = resolve_data_paths(data_cfg, fmt="rl", lam=self.lam, mu=self.mu)
        self.val_rl_rows = read_jsonl(self.paths["val"]) if self.paths["val"] and self.paths["val"].exists() else []
        if not self.val_rl_rows and self.paths["train"] and self.paths["train"].exists():
            self.val_rl_rows = read_jsonl(self.paths["train"])

        if self.mode == "tree":
            if not self.paths["train"] or not self.paths["train"].exists():
                raise FileNotFoundError(f"Tree-PPO rl train file not found; resolved={self.paths}")
            self.tree_ds = TreeRLDataset.from_jsonl(
                self.paths["train"],
                drop_incomplete=bool(ppo_cfg.get("drop_incomplete", False)),
                use_ipw=bool(ppo_cfg.get("use_ipw", True)),
                normalize_advantages=bool(ppo_cfg.get("normalize_advantages", False)),
            )
        elif self.mode == "online":
            self.task = build_task(cfg)
            self.router = build_router(cfg)
            self.fallback_act = self.router.roles["A"]
            self.train_scenarios = self._load_online_scenarios("train")
            self.val_scenarios = self._load_online_scenarios("val")
        else:
            raise ValueError(f"unknown ppo.mode {self.mode!r}; choose 'tree' or 'online'")

    def _load_online_scenarios(self, split: str) -> list[dict]:
        p = self.paths.get(f"{split}_scenarios")
        if p and Path(p).exists():
            return read_jsonl(p)
        if split == "train":
            # Sample synthetic scenarios on the fly if no scenario file is given
            from ..config import build_policies

            pol = build_policies(self.cfg)
            n_sc = int(self.cfg.get("scenarios", {}).get("n", 32))
            return pol.sampler.sample(self.task, n_sc)
        return []

    # ------------------------------------------------------------------ Offline Tree-PPO
    def _train_tree_ppo(self) -> dict:
        if len(self.tree_ds) == 0:
            raise ValueError("TreeRLDataset has 0 training states")

        state_To_idx = {r["state_id"]: i for i, r in enumerate(self.tree_ds.rows)}
        all_prompts = [r["prompt"] for r in self.tree_ds.rows]
        ref_cache = self.policy.compute_ref_log_probs(all_prompts)

        def _compute_old():
            pol_lps = self.policy.predict_log_probs(all_prompts)
            if not self.use_behavior_logprobs:
                return pol_lps
            out = pol_lps.copy()
            for i, r in enumerate(self.tree_ds.rows):
                if r["behavior_logprobs"] is not None:
                    out[i] = np.array(r["behavior_logprobs"], dtype=np.float32)
            return out

        old_cache = _compute_old()
        steps_per_epoch = max(1, (len(self.tree_ds) + self.batch_size - 1) // self.batch_size)
        total_steps = steps_per_epoch * self.epochs
        warmup_steps = int(round(total_steps * self.warmup_ratio))
        last_val: dict[str, float] = {}

        for epoch in range(1, self.epochs + 1):
            if self.terminate_flag:
                break
            self.epoch_num = epoch
            if self.refresh_old_every > 0 and epoch > 1 and (epoch - 1) % self.refresh_old_every == 0:
                old_cache = self.policy.predict_log_probs(all_prompts)

            ep_loss, ep_kl, ep_ent, ep_clip = [], [], [], []
            for batch in self.tree_ds.iter_batches(
                batch_size=self.batch_size, contrast_frac=self.contrast_frac, seed=self.seed + epoch
            ):
                b_idx = [state_To_idx[r["state_id"]] for r in batch]
                cur_lr = compute_scheduled_lr(
                    self.global_step, total_steps, self.lr, self.min_lr, warmup_steps, self.lr_schedule
                )
                m = self.policy.tree_ppo_step(
                    batch, old_cache[b_idx], ref_cache[b_idx], lr=cur_lr,
                    clip_eps=self.clip_eps, kl_coef=self.kl_coef, ent_coef=self.ent_coef,
                    surrogate=self.surrogate, max_grad_norm=self.max_grad_norm,
                )
                self.global_step += 1
                ep_loss.append(m["loss"])
                ep_kl.append(m["kl"])
                ep_ent.append(m["entropy"])
                ep_clip.append(m["clip_frac"])
                self.writer.add_scalars({"lr": cur_lr, **m}, self.global_step, group_name="train_step")
                if self.target_kl is not None and m["kl"] > 1.5 * self.target_kl:
                    break

            train_metrics = {
                "epoch": epoch,
                "loss": round(sum(ep_loss) / max(1, len(ep_loss)), 5),
                "kl": round(sum(ep_kl) / max(1, len(ep_kl)), 5),
                "entropy": round(sum(ep_ent) / max(1, len(ep_ent)), 5),
                "clip_frac": round(sum(ep_clip) / max(1, len(ep_clip)), 4),
            }
            self.writer.add_scalars(train_metrics, epoch, group_name="train")

            if epoch % self.eval_every == 0 or epoch == self.epochs:
                val_metrics = evaluate_policy_on_tree(self.policy, self.val_rl_rows) if self.val_rl_rows else {}
                self.writer.add_scalars(val_metrics, epoch, group_name="val")
                score = val_metrics.get("expected_value", -train_metrics["loss"])
                self.update_best(float(score), {"train": train_metrics, "val": val_metrics})
                last_val = val_metrics

            if self.save_every > 0 and epoch % self.save_every == 0:
                self.save_checkpoint(f"epoch_{epoch:03d}", {"train": train_metrics, "val": last_val})

        return self.finalize_training(
            {"final_val": last_val, "n_states": len(self.tree_ds)},
            close_writer=not bool(self.cfg.get("_defer_writer_close", False)),
        )

    # ------------------------------------------------------------------ Online Rollout-PPO
    def collect_rollouts(self, scenarios: list[dict], iteration: int) -> RolloutBuffer:
        rng = random.Random(derive_seed(self.seed, "online_rollout", iteration))
        if self.adv_mode == "grpo":
            n_unique = max(1, self.rollout_episodes // max(1, self.group_size))
            chosen = [scenarios[rng.randrange(len(scenarios))] for _ in range(n_unique)]
            batch_scs = [sc for sc in chosen for _ in range(self.group_size)]
            seeds = [derive_seed(self.seed, iteration, g_i, k) for g_i in range(n_unique) for k in range(self.group_size)]
            group_ids = [f"{sc['scenario_id']}_g{g_i}" for g_i, sc in enumerate(chosen) for _ in range(self.group_size)]
        else:
            batch_scs = [scenarios[rng.randrange(len(scenarios))] for _ in range(self.rollout_episodes)]
            seeds = [derive_seed(self.seed, iteration, i, sc["scenario_id"]) for i, sc in enumerate(batch_scs)]
            group_ids = [sc["scenario_id"] for sc in batch_scs]

        self.router.roles["A"] = self.policy.as_backend(deterministic=False, fallback_act_backend=self.fallback_act)
        venv = VecCommEnv(self.task, self.router, lam=self.lam, mu=self.mu, step_cost_shaping=self.step_cost_shaping)
        obses = venv.reset(batch_scs, seeds=seeds)
        n_envs = venv.num_envs
        ep_trajs: list[list[StepTransition]] = [[] for _ in range(n_envs)]
        ep_infos: list[dict] = [{} for _ in range(n_envs)]
        need_values = self.adv_mode == "gae"

        step_num = 0
        while not all(venv.dones):
            active = [i for i, d in enumerate(venv.dones) if not d]
            prompts = [obses[i]["policy_messages"] for i in active]
            lps = self.policy.predict_log_probs(prompts)
            ref_lps = self.policy.compute_ref_log_probs(prompts)
            vals = self.policy.predict_values(prompts) if need_values else np.zeros(len(active), dtype=np.float32)

            decisions: list[str | None] = [None] * n_envs
            chosen_idx_map: dict[int, int] = {}
            for j, env_i in enumerate(active):
                probs = np.exp(lps[j] - np.max(lps[j]))
                probs = probs / probs.sum()
                r_step = random.Random(derive_seed(seeds[env_i], step_num, "sample_action"))
                a_idx = r_step.choices([0, 1, 2], weights=[float(p) for p in probs])[0]
                decisions[env_i] = IDX_TO_ACTION[a_idx]
                chosen_idx_map[env_i] = a_idx

            next_obses, rewards, dones, infos = venv.step(decisions)
            for j, env_i in enumerate(active):
                a_idx = chosen_idx_map[env_i]
                ep_trajs[env_i].append(
                    StepTransition(
                        prompt=prompts[j],
                        action_idx=a_idx,
                        old_logprob=float(lps[j, a_idx]),
                        old_all_logprobs=[float(x) for x in lps[j]],
                        ref_all_logprobs=[float(x) for x in ref_lps[j]],
                        value=float(vals[j]),
                        reward=float(rewards[env_i]),
                        done=bool(dones[env_i]),
                        episode_id=env_i,
                        group_id=group_ids[env_i],
                    )
                )
                if dones[env_i]:
                    ev = infos[env_i]
                    ep_ret = ev["R_task"] - self.lam * ev["C_comm"] - self.mu * ev["n_steps"]
                    ep_infos[env_i] = {
                        "episode_return": ep_ret,
                        "R_task": ev["R_task"],
                        "C_comm": ev["C_comm"],
                        "n_steps": ev["n_steps"],
                        "total_asks": sum(ev.get("n_asks", {}).values()),
                    }
            obses = next_obses
            step_num += 1

        buf = RolloutBuffer()
        for env_i in range(n_envs):
            buf.add_episode(ep_trajs[env_i], ep_infos[env_i])
        buf.finalize(adv_mode=self.adv_mode, gamma=self.gamma, gae_lambda=self.gae_lambda, normalize_advantages=True)
        return buf

    def evaluate_online(self, scenarios: list[dict]) -> dict[str, float]:
        if not scenarios:
            return {}
        from .player import CommPlayer

        player = CommPlayer(self.cfg, policy=self.policy, task=self.task, router=self.router)
        res = player.evaluate_episodes(scenarios, lam=self.lam, mu=self.mu, deterministic=True)
        return {
            "eval_return": res["value"],
            "eval_success": res["success"],
            "eval_cost": res["cost"],
            "eval_asks": res["asks_per_episode"],
        }

    def _train_online_ppo(self) -> dict:
        total_iters = self.epochs
        est_steps_per_iter = max(1, (self.rollout_episodes * 3 // max(1, self.batch_size)) * self.ppo_epochs)
        total_steps = total_iters * est_steps_per_iter
        warmup_steps = int(round(total_steps * self.warmup_ratio))
        train_value = self.adv_mode == "gae"
        last_val: dict[str, float] = {}

        for it in range(1, total_iters + 1):
            if self.terminate_flag:
                break
            self.epoch_num = it
            buf = self.collect_rollouts(self.train_scenarios, iteration=it)
            roll_summary = buf.summary()

            it_loss, it_kl, it_ent, it_clip = [], [], [], []
            stop_early = False
            for p_ep in range(self.ppo_epochs):
                if stop_early:
                    break
                for batch in buf.iter_batches(self.batch_size, seed=derive_seed(self.seed, it, p_ep), shuffle=True):
                    cur_lr = compute_scheduled_lr(
                        self.global_step, max(total_steps, self.global_step + 1),
                        self.lr, self.min_lr, warmup_steps, self.lr_schedule,
                    )
                    m = self.policy.online_ppo_step(
                        batch, lr=cur_lr, clip_eps=self.clip_eps, kl_coef=self.kl_coef,
                        ent_coef=self.ent_coef, vf_coef=self.vf_coef, train_value=train_value,
                        max_grad_norm=self.max_grad_norm,
                    )
                    self.global_step += 1
                    it_loss.append(m["loss"])
                    it_kl.append(m["kl"])
                    it_ent.append(m["entropy"])
                    it_clip.append(m["clip_frac"])
                    self.writer.add_scalars({"lr": cur_lr, **m}, self.global_step, group_name="train_step")
                    if self.target_kl is not None and m["kl"] > 1.5 * self.target_kl:
                        stop_early = True
                        break

            train_metrics = {
                "iteration": it,
                **roll_summary,
                "loss": round(sum(it_loss) / max(1, len(it_loss)), 5),
                "kl": round(sum(it_kl) / max(1, len(it_kl)), 5),
                "entropy": round(sum(it_ent) / max(1, len(it_ent)), 5),
                "clip_frac": round(sum(it_clip) / max(1, len(it_clip)), 4),
            }
            self.writer.add_scalars(train_metrics, it, group_name="train")

            if it % self.eval_every == 0 or it == total_iters:
                val_metrics: dict[str, float] = {}
                if self.val_scenarios:
                    val_metrics.update(self.evaluate_online(self.val_scenarios))
                if self.val_rl_rows:
                    val_metrics.update(evaluate_policy_on_tree(self.policy, self.val_rl_rows))
                if not val_metrics:
                    val_metrics = {"eval_return": roll_summary["return_mean"]}
                self.writer.add_scalars(val_metrics, it, group_name="val")
                score = val_metrics.get("eval_return", val_metrics.get("expected_value", roll_summary["return_mean"]))
                self.update_best(float(score), {"train": train_metrics, "val": val_metrics})
                last_val = val_metrics

            if self.save_every > 0 and it % self.save_every == 0:
                self.save_checkpoint(f"iter_{it:03d}", {"train": train_metrics, "val": last_val})

        return self.finalize_training(
            {"final_val": last_val, "mode": "online", "adv_mode": self.adv_mode},
            close_writer=not bool(self.cfg.get("_defer_writer_close", False)),
        )

    def train(self) -> dict:
        prev_sig = self._install_sigterm_handler()
        try:
            if self.mode == "tree":
                return self._train_tree_ppo()
            return self._train_online_ppo()
        finally:
            self._restore_sigterm_handler(prev_sig)
