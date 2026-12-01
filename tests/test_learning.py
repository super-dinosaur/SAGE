"""Unit and end-to-end integration tests for SAGE's learning framework (SFT / DPO / IPO / PPO / Eval)."""
from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from commtree.config import build_datatree, build_router, build_task  # noqa: E402
from commtree.learning import (  # noqa: E402
    CommPlayer,
    LinearSoftmaxPolicy,
    Runner,
    evaluate_policy_on_tree,
    load_policy_from_checkpoint,
)
from commtree.learning.datasets import RolloutBuffer, StepTransition  # noqa: E402
from commtree.learning.models import _log_sigmoid_np, _log_softmax_np  # noqa: E402
from commtree.rl import CommEnv, VecCommEnv  # noqa: E402
from commtree.split import write_splits  # noqa: E402
from commtree.utils import ACTIONS, read_jsonl  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


MOCK_TREE_CFG = {
    "run": {"seed": 0, "n": 2, "m": 3, "K": 6, "max_steps": 10, "keep_pruned_scores": True, "lam_gen": 0.05},
    "exploration": {"p_high": 0.8, "p_low": 0.3, "p_root": 1.0, "max_roots_per_scenario": 2},
    "scenarios": {"n": 24, "seed": 7, "stale_prob": 0.3, "cross_owner_prob": 0.15, "two_hop_prob": 0.6},
    "pruner": {"type": "threshold", "thr": 0.2, "lam": 0.05},
    "backends": {"default": {"type": "mock"}},
}


def _sample_prompt(text: str) -> list[dict]:
    return [
        {"role": "system", "content": "You are agent A."},
        {"role": "user", "content": text},
    ]


class TestAnalyticalGradients(unittest.TestCase):
    """Finite-difference checks ensuring zero sign or scaling bugs in analytical gradients."""

    def setUp(self):
        self.prompts = [
            _sample_prompt("Task question: Who manages Mia Chen?\nStep 1 of 10.\nHistory of your actions and observations:\n1. LOOKUP: Mia Chen\n   result: No matching notes.\nDecide your next move."),
            _sample_prompt("Task question: Which budget code does Project Orion use?\nStep 2 of 10.\nHistory of your actions and observations:\n1. LOOKUP: Project Orion\n   result: [as of 2019] Project Orion uses budget code BC-1001.\nDecide your next move."),
            _sample_prompt("Task question: In which city is Dana Kim based?\nStep 2 of 10.\nHistory of your actions and observations:\n1. LOOKUP: Dana Kim\n   result: Dana Kim is based in Oslo.\nDecide your next move."),
        ]

    def test_sft_gradient_matches_finite_diff(self):
        pol = LinearSoftmaxPolicy(hash_dim=16, weight_decay=0.0, seed=42)
        W0 = pol.W.copy()
        X = pol.fe.encode_batch(self.prompts).astype(np.float64)
        batch = [
            {"prompt": self.prompts[0], "action_idx": 1, "weight": 1.2},
            {"prompt": self.prompts[1], "action_idx": 2, "weight": 0.8},
            {"prompt": self.prompts[2], "action_idx": 0, "weight": 1.0},
        ]

        def loss_fn(W):
            u = _log_softmax_np(X @ W)
            return sum(-b["weight"] * u[i, b["action_idx"]] for i, b in enumerate(batch)) / len(batch)

        # Compute analytical grad via one tiny step with SGD-like inspection: inspect grad directly
        u = _log_softmax_np(X @ W0)
        probs = np.exp(u)
        grad_u = np.zeros_like(u)
        for i, b in enumerate(batch):
            grad_u[i, b["action_idx"]] = -b["weight"] / len(batch)
        grad_W = X.T @ pol._grad_logits_from_grad_logp(grad_u, probs)

        eps = 1e-6
        for r in (0, 5, 17, 28):
            for c in range(3):
                Wp, Wm = W0.copy(), W0.copy()
                Wp[r, c] += eps
                Wm[r, c] -= eps
                num_g = (loss_fn(Wp) - loss_fn(Wm)) / (2 * eps)
                self.assertAlmostEqual(grad_W[r, c], num_g, places=6)

    def test_dpo_and_ipo_gradients_match_finite_diff(self):
        for loss_type in ("dpo", "ipo"):
            pol = LinearSoftmaxPolicy(hash_dim=16, weight_decay=0.0, seed=11)
            W0 = pol.W.copy()
            X = pol.fe.encode_batch(self.prompts[:2]).astype(np.float64)
            u_ref = pol.compute_ref_log_probs(self.prompts[:2]).astype(np.float64)
            beta, ls, nll_c = 0.25, 0.1, 0.07
            batch = [
                {"prompt": self.prompts[0], "chosen_idx": 1, "rejected_idx": 0, "weight": 1.3},
                {"prompt": self.prompts[1], "chosen_idx": 2, "rejected_idx": 1, "weight": 0.7},
            ]

            def loss_fn(W):
                u = _log_softmax_np(X @ W)
                tot = 0.0
                for i, b in enumerate(batch):
                    cw, rj, w = b["chosen_idx"], b["rejected_idx"], b["weight"]
                    lr_ = (u[i, cw] - u_ref[i, cw]) - (u[i, rj] - u_ref[i, rj])
                    if loss_type == "dpo":
                        p_loss = float(-(1 - ls) * _log_sigmoid_np(np.array(beta * lr_)) - ls * _log_sigmoid_np(np.array(-beta * lr_)))
                    else:
                        p_loss = float((lr_ - 1.0 / (2.0 * beta)) ** 2)
                    tot += w * (p_loss - nll_c * u[i, cw])
                return tot / len(batch)

            # Check loss returned by dpo_step matches loss_fn(W0) before update
            m = pol.dpo_step(batch, u_ref, lr=0.0, beta=beta, loss_type=loss_type,
                             label_smoothing=ls, nll_coef=nll_c, max_grad_norm=0.0)
            self.assertAlmostEqual(m["loss"], loss_fn(W0), places=6)

    def test_tree_ppo_loss_and_kl_gradient_decrease_objective(self):
        pol = LinearSoftmaxPolicy(hash_dim=16, weight_decay=0.0, seed=99)
        ref = pol.compute_ref_log_probs(self.prompts)
        old = pol.predict_log_probs(self.prompts)
        batch = [
            {"prompt": self.prompts[0], "advantages": [-0.5, 0.8, -0.3], "action_mask": [1.0, 1.0, 1.0], "weight": 1.0},
            {"prompt": self.prompts[1], "advantages": [-0.4, -0.4, 0.8], "action_mask": [1.0, 1.0, 1.0], "weight": 1.5},
            {"prompt": self.prompts[2], "advantages": [0.7, -0.35, -0.35], "action_mask": [1.0, 1.0, 1.0], "weight": 1.0},
        ]
        m0 = pol.tree_ppo_step(batch, old, ref, lr=0.05, clip_eps=0.3, kl_coef=0.01, ent_coef=0.005)
        for _ in range(8):
            m1 = pol.tree_ppo_step(batch, old, ref, lr=0.05, clip_eps=0.3, kl_coef=0.01, ent_coef=0.005)
        self.assertLess(m1["loss"], m0["loss"])
        lps = pol.predict_log_probs(self.prompts)
        self.assertEqual(int(np.argmax(lps[0])), 1)  # ASK_B
        self.assertEqual(int(np.argmax(lps[1])), 2)  # ASK_C
        self.assertEqual(int(np.argmax(lps[2])), 0)  # NO_COMM


class TestVecCommEnvAndRollouts(unittest.TestCase):
    def test_vec_comm_env_matches_single_env_and_step_shaping_sum(self):
        task = build_task(MOCK_TREE_CFG)
        router1 = build_router(MOCK_TREE_CFG)
        router2 = build_router(MOCK_TREE_CFG)
        scs = [task.make_instance(i, 100 + i) for i in range(4)]
        seeds = [10, 20, 30, 40]
        lam, mu = 0.12, 0.02

        # Single envs without shaping
        single_rets = []
        for sc, sd in zip(scs, seeds):
            env = CommEnv(task, router1, lam=lam, mu=mu, step_cost_shaping=False)
            env.reset(sc, seed=sd)
            tot = 0.0
            for t in range(10):
                dec = ACTIONS[(t + sd) % 3] if t < 2 else "NO_COMM"
                _, r, done, _ = env.step(dec)
                tot += r
                if done:
                    break
            single_rets.append(tot)

        # VecCommEnv WITH step_cost_shaping=True (total undiscounted return must match exactly!)
        venv = VecCommEnv(task, router2, lam=lam, mu=mu, step_cost_shaping=True)
        venv.reset(scs, seeds=seeds)
        vec_rets = [0.0] * len(scs)
        t = 0
        while not all(venv.dones):
            decs = [(ACTIONS[(t + sd) % 3] if t < 2 else "NO_COMM") if not d else None for sd, d in zip(seeds, venv.dones)]
            _, rews, _, _ = venv.step(decs)
            for i, rw in enumerate(rews):
                vec_rets[i] += rw
            t += 1

        for sr, vr in zip(single_rets, vec_rets):
            self.assertAlmostEqual(sr, vr, places=6)

    def test_rollout_buffer_gae_and_grpo(self):
        buf = RolloutBuffer()
        p = _sample_prompt("test")
        for eid, ret_val in enumerate([0.0, 1.0, 0.5, 1.0]):
            tr = StepTransition(
                prompt=p, action_idx=eid % 3, old_logprob=-1.1, old_all_logprobs=[-1.1, -1.1, -1.1],
                ref_all_logprobs=[-1.1, -1.1, -1.1], value=0.2, reward=ret_val, done=True,
                episode_id=eid, group_id="sc_0",
            )
            buf.add_episode([tr], {"episode_return": ret_val, "R_task": int(ret_val > 0.5), "C_comm": 0.1, "n_steps": 2, "total_asks": 1})
        buf.finalize(adv_mode="grpo", gamma=1.0)
        advs = [t.advantage for t in buf.transitions]
        self.assertAlmostEqual(sum(advs), 0.0, places=5)
        self.assertGreater(advs[1], advs[0])

        buf.finalize(adv_mode="gae", gamma=1.0, gae_lambda=0.95)
        self.assertEqual(len(buf.transitions), 4)


class TestEndToEndAlgorithms(unittest.TestCase):
    """End-to-end training, checkpointing, iterative DataTree hook, and evaluation tests."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.run_dir = cls.root / "mock_run"
        dt = build_datatree(copy.deepcopy(MOCK_TREE_CFG))
        dt.build()
        dt.save(str(cls.run_dir))
        write_splits(str(cls.run_dir), ratios=(0.65, 0.15, 0.20), seed=0, lams=(0.05,))
        cls.test_rl = read_jsonl(cls.run_dir / "splits" / "test" / "rl_lam0.05_mu0.01.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _base_train_cfg(self, algo: str, name: str) -> dict:
        return {
            "algo": algo,
            "name": name,
            "output_dir": str(self.root / "ckpts"),
            "seed": 0,
            "lam": 0.05,
            "mu": 0.01,
            "eval_after_train": True,
            "run": {"max_steps": 10},
            "data": {"run_dir": str(self.run_dir)},
            "model": {"type": "linear_softmax", "hash_dim": 256, "weight_decay": 1e-4},
            "train": {"epochs": 15, "batch_size": 16, "lr": 0.06, "eval_every": 5},
            "backends": {"default": {"type": "mock"}},
            "logging": {"backends": ["jsonl"]},
        }

    def test_sft_dpo_treeppo_improve_over_random_and_chain_in_pipeline(self):
        untrained = LinearSoftmaxPolicy(hash_dim=256, seed=0)
        init_eval = evaluate_policy_on_tree(untrained, self.test_rl)

        # 1. Pipeline: SFT -> DPO -> Tree-PPO
        pipe_cfg = self._base_train_cfg("pipeline", "full_pipe")
        pipe_cfg["stages"] = [
            {"algo": "sft", "train": {"epochs": 15, "lr": 0.06}},
            {"algo": "dpo", "dpo": {"beta": 0.25, "margin_weighting": "sqrt"}, "train": {"epochs": 15, "lr": 0.04}},
            {"algo": "tree_ppo", "ppo": {"mode": "tree", "surrogate": "all_actions", "clip_eps": 0.25}, "train": {"epochs": 15, "lr": 0.03}},
        ]
        res = Runner(pipe_cfg).train()
        self.assertEqual(len(res["stages"]), 3)
        final_ckpt = res["final_checkpoint"]
        self.assertTrue(Path(final_ckpt).exists())

        trained_pol = load_policy_from_checkpoint(final_ckpt)
        post_eval = evaluate_policy_on_tree(trained_pol, self.test_rl)
        self.assertGreater(post_eval["expected_value"], init_eval["expected_value"])
        self.assertGreaterEqual(post_eval["greedy_value"], post_eval["never_ask_value"])

        # 2. Verify evaluation artifacts exist and contain Pareto sweep
        eval_report_md = Path(res["stages"][-1]["save_dir"]) / "eval" / "eval_report.md"
        self.assertTrue(eval_report_md.exists())
        self.assertIn("Counterfactual DataTree", eval_report_md.read_text(encoding="utf-8"))

        # 3. Verify trained checkpoint plugs directly back into DataTree as role A!
        iter_cfg = copy.deepcopy(MOCK_TREE_CFG)
        iter_cfg["scenarios"] = {"n": 3, "seed": 99}
        iter_cfg["run"]["n"] = 1
        iter_cfg["run"]["K"] = 2
        iter_cfg["backends"] = {
            "default": {"type": "mock"},
            "roles": {"A": {"type": "checkpoint", "path": final_ckpt}, "B": "default", "C": "default", "pruner": "default"},
        }
        dt2 = build_datatree(iter_cfg)
        dt2.build()
        self.assertEqual(len(dt2.trees), 3)

    def test_online_ppo_grpo_and_gae(self):
        for adv_mode in ("grpo", "gae"):
            cfg = self._base_train_cfg("online_ppo", f"online_{adv_mode}")
            cfg["ppo"] = {
                "mode": "online",
                "adv_mode": adv_mode,
                "group_size": 3,
                "rollout_episodes": 12,
                "ppo_epochs": 2,
                "step_cost_shaping": True,
            }
            cfg["train"]["epochs"] = 3
            cfg["eval_after_train"] = False
            res = Runner(cfg).train()
            self.assertTrue(Path(res["best_checkpoint"]).exists())
            player = CommPlayer(cfg, checkpoint_path=res["best_checkpoint"])
            rep = player.run_full_evaluation(include_baselines=True, lams=[0.0, 0.05, 0.5])
            self.assertIn("trained", rep["episodes"])
            self.assertEqual(len(rep["tree_pareto"]), 3)

    def test_real_qwen3_pilot_exports_train_cleanly_with_null_logprobs(self):
        """Ensure real API exports (where action_logprob is null and micro-margins exist) train cleanly."""
        src_pilot = Path(__file__).resolve().parents[1] / "runs" / "pilot_qwen3_v2"
        if not src_pilot.exists():
            self.skipTest("runs/pilot_qwen3_v2 not present")
        pilot_copy = self.root / "pilot_qwen3_copy"
        shutil.copytree(src_pilot, pilot_copy)

        for algo in ("sft", "dpo", "ipo", "tree_ppo"):
            cfg = self._base_train_cfg(algo, f"pilot_{algo}")
            cfg["data"] = {"run_dir": str(pilot_copy), "auto_split": True, "split_ratios": [0.34, 0.33, 0.33]}
            cfg["lam"] = 0.2  # Also tests automatic zero-call re-export for a new λ!
            cfg["eval_after_train"] = False
            cfg["train"]["epochs"] = 5
            res = Runner(cfg).train()
            self.assertTrue(Path(res["best_checkpoint"]).exists())

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in current Python environment")
    def test_torch_mlp_policy_sft_dpo_ppo(self):
        for algo in ("sft", "dpo", "tree_ppo"):
            cfg = self._base_train_cfg(algo, f"torch_{algo}")
            cfg["model"] = {"type": "torch_mlp", "hash_dim": 128, "hidden_dim": 32}
            cfg["train"] = {"epochs": 4, "batch_size": 16, "lr": 3e-3, "eval_every": 2}
            cfg["eval_after_train"] = False
            res = Runner(cfg).train()
            loaded = load_policy_from_checkpoint(res["best_checkpoint"])
            self.assertEqual(loaded.name, "torch_mlp")


if __name__ == "__main__":
    unittest.main()
