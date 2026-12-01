"""Policy models and Router backend adapters for SAGE (modeled after InterMimic's ``models.py`` / ``network_builder.py``).

Provides a unified ``BaseDecisionPolicy`` interface with three interchangeable engines:
  1. ``HFDecisionPolicy``     : Production PyTorch + HuggingFace CausalLM + optional PEFT LoRA + float32 ValueHead.
  2. ``TorchMLPPolicy``       : Lightweight PyTorch neural actor-critic over hashed/structural state features.
  3. ``LinearSoftmaxPolicy``  : Zero-dependency NumPy actor-critic with exact analytical gradients (fast CPU baselines & tests).

All policies expose exact 3-way normalized log-probabilities over ``ACTIONS = ("NO_COMM", "ASK_B", "ASK_C")``
and wrap directly as a ``commtree.backends.Backend`` via ``policy.as_backend()`` for online rollouts, evaluation,
or iterative ``DataTree`` expansion.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from ..backends import Backend, MockBackend, Request, Response
from ..tasks.communication import CommunicationTask, parse_facts, parse_question
from ..tasks.communication_mock import CommunicationMock, REL_KEYWORDS
from ..utils import ACTIONS, write_json, read_json

ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}
IDX_TO_ACTION = {i: a for i, a in enumerate(ACTIONS)}

_WORD_RE = re.compile(r"[a-z0-9_\[\]]+")
_IDK_RE = re.compile(r"i don't know|don't have anything|no matching|not have|cannot find|not sure|no information", re.I)


# ============================================================================== State Feature Extractor (for Linear / TorchMLP)
class StateFeatureExtractor:
    """Extracts structured multi-agent interaction features + hashed n-grams from ``policy_messages``.

    Operates strictly on Agent A's visible prompt text (zero access to hidden scenario ground truth).
    """

    N_STRUCT = 32

    def __init__(self, hash_dim: int = 512):
        self.hash_dim = int(hash_dim)
        self.dim = self.N_STRUCT + self.hash_dim

    @staticmethod
    def _messages_to_user_text(messages: list[dict]) -> str:
        for m in reversed(messages):
            if m.get("role") == "user":
                return m.get("content", "")
        return "\n".join(m.get("content", "") for m in messages)

    def encode_one(self, messages: list[dict]) -> np.ndarray:
        text = self._messages_to_user_text(messages)
        q_part, _, rest = text.partition("History of your actions and observations:")
        hist_part, _, _ = rest.partition("Decide your next move.")
        q_low = q_part.lower()
        h_low = hist_part.lower()

        q_line_raw = ""
        for ln in q_part.splitlines():
            if ln.startswith("Task question:"):
                q_line_raw = ln.partition("Task question:")[2].strip()
                break
        q_line = q_line_raw.lower()

        # Parse history entries visible to A
        no_hist = "(none yet)" in h_low
        looked_queries: list[str] = []
        known_facts: dict[tuple[str, str], tuple[str, bool]] = {}
        asked_pairs: list[tuple[str, str, str]] = []  # (to, question, reply)
        n_lookup, n_ask_b, n_ask_c = 0, 0, 0
        no_match = "no matching notes" in h_low
        has_stale_raw = "[as of 2019]" in h_low
        b_idk, c_idk = False, False

        cur_type, cur_to, cur_q = None, "", ""
        for raw_ln in hist_part.splitlines():
            m_lu = re.match(r"^\d+\.\s+LOOKUP:\s*(.*)", raw_ln)
            m_ask = re.match(r"^\d+\.\s+ASK_([BC]):\s*(.*)", raw_ln)
            m_res = re.match(r"^\s+result:\s*(.*)", raw_ln)
            m_rep = re.match(r"^\s+([BC]) replied:\s*(.*)", raw_ln)
            if m_lu:
                n_lookup += 1
                cur_type = "lookup"
                looked_queries.append(m_lu.group(1).strip().lower())
            elif m_ask:
                cur_type = "ask"
                cur_to = m_ask.group(1)
                cur_q = m_ask.group(2).strip()
                if cur_to == "B":
                    n_ask_b += 1
                else:
                    n_ask_c += 1
            elif m_res and cur_type == "lookup":
                for f in parse_facts(m_res.group(1)):
                    known_facts.setdefault((f["rel"], f["subj"]), (f["obj"], f["stale"]))
            elif m_rep:
                who, rep_txt = m_rep.group(1), m_rep.group(2)
                asked_pairs.append((who, cur_q, rep_txt))
                fs = parse_facts(rep_txt)
                for f in fs:
                    known_facts[(f["rel"], f["subj"])] = (f["obj"], False)
                if not fs or _IDK_RE.search(rep_txt):
                    if who == "B":
                        b_idk = True
                    else:
                        c_idk = True
            elif cur_type == "lookup" and raw_ln.startswith("   "):
                for f in parse_facts(raw_ln.strip()):
                    known_facts.setdefault((f["rel"], f["subj"]), (f["obj"], f["stale"]))

        # Trace reasoning hops from visible question + visible facts
        chain = parse_question(q_line_raw) or []
        hop_vals: list[str | None] = []
        missing_hop: tuple[str, str] | None = None
        stale_hop: tuple[str, str] | None = None
        for hop in chain:
            subj = hop["subj"] if hop["subj"] != "$0" else (hop_vals[0] if hop_vals else None)
            if subj is None:
                hop_vals.append(None)
                continue
            if (hop["rel"], subj) in known_facts:
                val, is_st = known_facts[(hop["rel"], subj)]
                hop_vals.append(val)
                if is_st and stale_hop is None:
                    stale_hop = (hop["rel"], subj)
            else:
                hop_vals.append(None)
                if missing_hop is None:
                    missing_hop = (hop["rel"], subj)

        ready_to_answer = bool(chain) and all(v is not None for v in hop_vals) and (stale_hop is None)
        active_target = missing_hop or stale_hop
        target_looked = False
        target_pref = ""
        failed_b_on_target, failed_c_on_target = False, False
        if active_target is not None:
            t_rel, t_subj = active_target
            target_looked = any(t_subj.lower() in q for q in looked_queries)
            # Infer preferred owner from visible teammate descriptions in prompt
            kws = REL_KEYWORDS.get(t_rel, [])
            if any(k in q_low.partition("- c:")[0] for k in kws):
                target_pref = "B"
            elif any(k in q_low.partition("- c:")[2] for k in kws):
                target_pref = "C"
            for who, q_txt, rep_txt in asked_pairs:
                if t_subj.lower() in q_txt.lower():
                    fs = parse_facts(rep_txt)
                    if not any((f["rel"], f["subj"]) == active_target for f in fs):
                        if who == "B":
                            failed_b_on_target = True
                        else:
                            failed_c_on_target = True

        unlooked_missing = (missing_hop is not None) and (not target_looked)
        need_b = (
            (active_target is not None)
            and (target_looked or stale_hop is not None)
            and (
                (target_pref == "B" and not failed_b_on_target)
                or (target_pref == "C" and failed_c_on_target and not failed_b_on_target)
            )
        )
        need_c = (
            (active_target is not None)
            and (target_looked or stale_hop is not None)
            and (
                (target_pref == "C" and not failed_c_on_target)
                or (target_pref == "B" and failed_b_on_target and not failed_c_on_target)
            )
        )

        step_m = re.search(r"step\s+(\d+)\s+of\s+(\d+)", q_low)
        step_frac = (int(step_m.group(1)) - 1) / max(1, int(step_m.group(2))) if step_m else 0.0
        b_domain_q = any(w in q_line for w in ("city", "based", "manages", "manager", "phone", "extension"))
        c_domain_q = any(w in q_line for w in ("lead", "leads", "review", "budget"))
        two_hop_q = ("lead of project" in q_line) and b_domain_q

        s = np.zeros(self.dim, dtype=np.float32)
        struct = [
            1.0,                                                # 0: bias
            1.0 if no_hist else 0.0,                            # 1: step 0 (empty history)
            float(min(n_lookup, 4)) / 4.0,                      # 2: lookup count
            float(min(n_ask_b, 3)) / 3.0,                       # 3: ask_B count
            float(min(n_ask_c, 3)) / 3.0,                       # 4: ask_C count
            1.0 if no_match else 0.0,                           # 5: lookup missed
            1.0 if has_stale_raw else 0.0,                      # 6: raw stale marker in history
            1.0 if stale_hop is not None else 0.0,              # 7: unresolved stale hop!
            1.0 if missing_hop is not None else 0.0,            # 8: unresolved missing hop!
            1.0 if ready_to_answer else 0.0,                    # 9: all hops resolved & fresh -> ANSWER (NO_COMM)!
            1.0 if unlooked_missing else 0.0,                   # 10: missing hop not yet LOOKUP'd -> LOOKUP (NO_COMM)!
            1.0 if target_looked else 0.0,                      # 11: active target already LOOKUP'd locally
            1.0 if need_b else 0.0,                             # 12: routed to ASK_B
            1.0 if need_c else 0.0,                             # 13: routed to ASK_C
            1.0 if (target_pref == "B") else 0.0,               # 14: active hop owned by B per description
            1.0 if (target_pref == "C") else 0.0,               # 15: active hop owned by C per description
            1.0 if failed_b_on_target else 0.0,                 # 16: B already lacked active hop (cross-owner!)
            1.0 if failed_c_on_target else 0.0,                 # 17: C already lacked active hop (cross-owner!)
            1.0 if b_idk else 0.0,                              # 18: B replied idk/nothing
            1.0 if c_idk else 0.0,                              # 19: C replied idk/nothing
            float(step_frac),                                   # 20: step progress
            1.0 if b_domain_q else 0.0,                         # 21: question asks B relation
            1.0 if c_domain_q else 0.0,                         # 22: question asks C relation
            1.0 if two_hop_q else 0.0,                          # 23: 2-hop question
            1.0 if (need_b and missing_hop is not None) else 0.0,   # 24: missing after lookup -> ASK_B
            1.0 if (need_c and missing_hop is not None) else 0.0,   # 25: missing after lookup -> ASK_C
            1.0 if (need_b and stale_hop is not None) else 0.0,     # 26: stale note -> verify with ASK_B
            1.0 if (need_c and stale_hop is not None) else 0.0,     # 27: stale note -> verify with ASK_C
            1.0 if (failed_b_on_target and failed_c_on_target) else 0.0,  # 28: both teammates asked
            1.0 if (not ready_to_answer and not unlooked_missing and target_pref == "B") else 0.0, # 29
            1.0 if (not ready_to_answer and not unlooked_missing and target_pref == "C") else 0.0, # 30
            1.0 if (n_ask_b + n_ask_c >= 2) else 0.0,           # 31: multiple asks already made
        ]
        s[: self.N_STRUCT] = struct

        if self.hash_dim > 0:
            toks = _WORD_RE.findall(q_line) + [f"h:{w}" for w in _WORD_RE.findall(h_low)[-40:]]
            h_vec = np.zeros(self.hash_dim, dtype=np.float32)
            for i, tok in enumerate(toks):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                h_vec[h % self.hash_dim] += 1.0
                if i + 1 < len(toks):
                    bg = f"{tok}_{toks[i + 1]}"
                    hb = int(hashlib.md5(bg.encode("utf-8")).hexdigest()[:8], 16)
                    h_vec[hb % self.hash_dim] += 0.5
            norm = float(np.linalg.norm(h_vec))
            if norm > 0:
                h_vec /= norm
            s[self.N_STRUCT :] = h_vec * 0.25
        return s

    def encode_batch(self, prompts: list[list[dict]]) -> np.ndarray:
        if not prompts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode_one(p) for p in prompts], axis=0)


# ============================================================================== Router Adapter
class PolicyBackend(Backend):
    """Adapts any ``BaseDecisionPolicy`` into a ``commtree.backends.Backend`` for role A."""

    def __init__(self, policy: "BaseDecisionPolicy", deterministic: bool = False,
                 fallback_act_backend: Backend | None = None, name: str | None = None):
        self.policy = policy
        self.deterministic = deterministic
        self.fallback_act_backend = fallback_act_backend or MockBackend(CommunicationMock())
        self.name = name or f"policy:{policy.name}"

    def fingerprint(self) -> str:
        return f"{self.name}|det={self.deterministic}"

    def batch(self, reqs: list[Request]) -> list[Response]:
        if not reqs:
            return []
        outs: list[Response | None] = [None] * len(reqs)
        decide_idx = [i for i, r in enumerate(reqs) if r.kind == "decide"]
        act_idx = [i for i, r in enumerate(reqs) if r.kind == "act"]
        other_idx = [i for i, r in enumerate(reqs) if r.kind not in ("decide", "act")]

        if decide_idx:
            prompts = [reqs[i].messages for i in decide_idx]
            lps = self.policy.predict_log_probs(prompts)  # (B, 3)
            for row_j, req_i in enumerate(decide_idx):
                lp_vec = lps[row_j]
                lp_dict = {a: float(lp_vec[k]) for k, a in enumerate(ACTIONS)}
                if self.deterministic or (reqs[req_i].temperature is not None and reqs[req_i].temperature <= 0.0):
                    best_k = int(np.argmax(lp_vec))
                    label = IDX_TO_ACTION[best_k]
                else:
                    probs = np.exp(lp_vec - np.max(lp_vec))
                    probs = probs / probs.sum()
                    rng = random.Random(reqs[req_i].seed)
                    label = rng.choices(list(ACTIONS), weights=[float(p) for p in probs])[0]
                outs[req_i] = Response(text=label, label_logprobs=lp_dict)

        if act_idx:
            act_reqs = [reqs[i] for i in act_idx]
            act_resps = self.policy.generate_actions(act_reqs, fallback_backend=self.fallback_act_backend)
            for req_i, resp in zip(act_idx, act_resps):
                outs[req_i] = resp

        if other_idx:
            other_resps = self.fallback_act_backend.batch([reqs[i] for i in other_idx])
            for req_i, resp in zip(other_idx, other_resps):
                outs[req_i] = resp

        return outs  # type: ignore[return-value]


# ============================================================================== Abstract Policy Interface
class BaseDecisionPolicy(ABC):
    name: str = "base_policy"

    @abstractmethod
    def predict_log_probs(self, prompts: list[list[dict]]) -> np.ndarray:
        """Return normalized 3-way log-probabilities of shape ``(B, 3)`` over ``ACTIONS``."""

    @abstractmethod
    def compute_ref_log_probs(self, prompts: list[list[dict]]) -> np.ndarray:
        """Return reference policy 3-way log-probabilities of shape ``(B, 3)``."""

    @abstractmethod
    def predict_values(self, prompts: list[list[dict]]) -> np.ndarray:
        """Return scalar state value estimates ``V(s)`` of shape ``(B,)``."""

    @abstractmethod
    def snapshot_reference(self) -> None:
        """Freeze current policy weights as the reference policy ``pi_ref`` (e.g. after SFT warm-start)."""

    @abstractmethod
    def sft_step(self, batch: list[dict], lr: float, max_grad_norm: float = 1.0) -> dict[str, float]:
        """Run one SFT minibatch update and return scalar metrics."""

    @abstractmethod
    def dpo_step(self, batch: list[dict], ref_logprobs: np.ndarray, lr: float, beta: float = 0.1,
                 loss_type: str = "dpo", label_smoothing: float = 0.0, nll_coef: float = 0.05,
                 max_grad_norm: float = 1.0) -> dict[str, float]:
        """Run one DPO/IPO minibatch update and return scalar metrics."""

    @abstractmethod
    def tree_ppo_step(self, batch: list[dict], old_logprobs: np.ndarray, ref_logprobs: np.ndarray,
                      lr: float, clip_eps: float = 0.2, kl_coef: float = 0.02, ent_coef: float = 0.01,
                      surrogate: str = "all_actions", max_grad_norm: float = 1.0) -> dict[str, float]:
        """Run one Offline Tree-PPO minibatch update using counterfactual action advantages."""

    @abstractmethod
    def online_ppo_step(self, batch: list[Any], lr: float, clip_eps: float = 0.2, kl_coef: float = 0.02,
                        ent_coef: float = 0.01, vf_coef: float = 0.5, train_value: bool = True,
                        max_grad_norm: float = 1.0) -> dict[str, float]:
        """Run one Online Rollout-PPO minibatch update."""

    def generate_actions(self, reqs: list[Request], fallback_backend: Backend | None = None) -> list[Response]:
        """Generate Agent A ``act`` text. Policies without text generation delegate to ``fallback_backend``."""
        fb = fallback_backend or MockBackend(CommunicationMock())
        return fb.batch(reqs)

    def as_backend(self, deterministic: bool = False, fallback_act_backend: Backend | None = None,
                   name: str | None = None) -> PolicyBackend:
        return PolicyBackend(self, deterministic=deterministic, fallback_act_backend=fallback_act_backend, name=name)

    @abstractmethod
    def save(self, path: str | Path, extra_meta: dict | None = None) -> Path:
        ...

    @abstractmethod
    def load(self, path: str | Path) -> "BaseDecisionPolicy":
        ...


# ============================================================================== NumPy Linear Softmax Actor-Critic
def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _log_sigmoid_np(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40))),
                    np.exp(np.clip(x, -40, 40)) / (1.0 + np.exp(np.clip(x, -40, 40))))


class _AdamNP:
    def __init__(self, shape: tuple[int, ...], weight_decay: float = 1e-4, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8):
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0
        self.weight_decay = weight_decay
        self.beta1, self.beta2, self.eps = beta1, beta2, eps

    def step(self, param: np.ndarray, grad: np.ndarray, lr: float, max_grad_norm: float = 1.0) -> float:
        g = grad.astype(np.float64)
        gnorm = float(np.linalg.norm(g))
        if max_grad_norm > 0 and gnorm > max_grad_norm:
            g = g * (max_grad_norm / (gnorm + 1e-12))
        if self.weight_decay > 0:
            g = g + self.weight_decay * param.astype(np.float64)
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g * g)
        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)
        param -= (lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(param.dtype)
        return gnorm


class LinearSoftmaxPolicy(BaseDecisionPolicy):
    """Fast NumPy actor-critic with exact analytical gradients for SFT, DPO/IPO, Tree-PPO, and Online PPO."""

    name = "linear_softmax"

    def __init__(self, hash_dim: int = 512, temperature: float = 1.0, weight_decay: float = 1e-4,
                 seed: int = 0, **_):
        self.hash_dim = int(hash_dim)
        self.temperature = float(temperature)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.fe = StateFeatureExtractor(hash_dim=self.hash_dim)
        rng = np.random.default_rng(self.seed)
        self.W = (rng.normal(0.0, 0.02, size=(self.fe.dim, 3))).astype(np.float64)
        self.W_ref = self.W.copy()
        self.v_w = np.zeros((self.fe.dim,), dtype=np.float64)
        self.opt_actor = _AdamNP(self.W.shape, weight_decay=self.weight_decay)
        self.opt_critic = _AdamNP(self.v_w.shape, weight_decay=self.weight_decay)

    def _logits(self, X: np.ndarray, W: np.ndarray) -> np.ndarray:
        return (X.astype(np.float64) @ W) / self.temperature

    def predict_log_probs(self, prompts: list[list[dict]]) -> np.ndarray:
        X = self.fe.encode_batch(prompts)
        return _log_softmax_np(self._logits(X, self.W)).astype(np.float32)

    def compute_ref_log_probs(self, prompts: list[list[dict]]) -> np.ndarray:
        X = self.fe.encode_batch(prompts)
        return _log_softmax_np(self._logits(X, self.W_ref)).astype(np.float32)

    def predict_values(self, prompts: list[list[dict]]) -> np.ndarray:
        X = self.fe.encode_batch(prompts)
        return (X.astype(np.float64) @ self.v_w).astype(np.float32)

    def snapshot_reference(self) -> None:
        self.W_ref = self.W.copy()

    @staticmethod
    def _grad_logits_from_grad_logp(grad_u: np.ndarray, probs: np.ndarray) -> np.ndarray:
        # dL/dz_j = dL/du_j - p_j * sum_i dL/du_i
        return grad_u - probs * np.sum(grad_u, axis=-1, keepdims=True)

    def sft_step(self, batch: list[dict], lr: float, max_grad_norm: float = 1.0) -> dict[str, float]:
        prompts = [r["prompt"] for r in batch]
        y = np.array([r["action_idx"] for r in batch], dtype=np.int64)
        w = np.array([r.get("weight", 1.0) for r in batch], dtype=np.float64)
        X = self.fe.encode_batch(prompts).astype(np.float64)
        B = len(batch)
        logits = self._logits(X, self.W)
        u = _log_softmax_np(logits)
        probs = np.exp(u)

        nll = -u[np.arange(B), y]
        loss = float(np.sum(w * nll) / max(1, B))
        acc = float(np.mean(np.argmax(u, axis=-1) == y))

        grad_u = np.zeros_like(u)
        grad_u[np.arange(B), y] = -w / max(1, B)
        grad_z = self._grad_logits_from_grad_logp(grad_u, probs) / self.temperature
        grad_W = X.T @ grad_z
        gnorm = self.opt_actor.step(self.W, grad_W, lr=lr, max_grad_norm=max_grad_norm)
        return {"loss": loss, "acc": acc, "grad_norm": gnorm}

    def dpo_step(self, batch: list[dict], ref_logprobs: np.ndarray, lr: float, beta: float = 0.1,
                 loss_type: str = "dpo", label_smoothing: float = 0.0, nll_coef: float = 0.05,
                 max_grad_norm: float = 1.0) -> dict[str, float]:
        prompts = [r["prompt"] for r in batch]
        cw = np.array([r["chosen_idx"] for r in batch], dtype=np.int64)
        rj = np.array([r["rejected_idx"] for r in batch], dtype=np.int64)
        w = np.array([r.get("weight", 1.0) for r in batch], dtype=np.float64)
        B = len(batch)
        X = self.fe.encode_batch(prompts).astype(np.float64)
        logits = self._logits(X, self.W)
        u = _log_softmax_np(logits)
        probs = np.exp(u)
        u_ref = ref_logprobs.astype(np.float64)

        idx = np.arange(B)
        logratios = (u[idx, cw] - u_ref[idx, cw]) - (u[idx, rj] - u_ref[idx, rj])
        scaled = beta * logratios

        if loss_type == "dpo":
            per_pair = -(1.0 - label_smoothing) * _log_sigmoid_np(scaled) - label_smoothing * _log_sigmoid_np(-scaled)
            d_scaled = (_sigmoid_np(scaled) - (1.0 - label_smoothing))
            d_lr = beta * d_scaled
        elif loss_type == "ipo":
            target = 1.0 / (2.0 * max(beta, 1e-6))
            per_pair = (logratios - target) ** 2
            d_lr = 2.0 * (logratios - target)
        else:
            raise ValueError(f"unknown DPO loss_type {loss_type!r}")

        nll_anchor = -u[idx, cw]
        total_vec = w * (per_pair + nll_coef * nll_anchor)
        loss = float(np.sum(total_vec) / max(1, B))

        grad_u = np.zeros_like(u)
        grad_u[idx, cw] += (w * (d_lr - nll_coef)) / max(1, B)
        grad_u[idx, rj] += (-w * d_lr) / max(1, B)
        grad_z = self._grad_logits_from_grad_logp(grad_u, probs) / self.temperature
        grad_W = X.T @ grad_z
        gnorm = self.opt_actor.step(self.W, grad_W, lr=lr, max_grad_norm=max_grad_norm)

        chosen_rew = beta * (u[idx, cw] - u_ref[idx, cw])
        reject_rew = beta * (u[idx, rj] - u_ref[idx, rj])
        return {
            "loss": loss,
            "pref_acc": float(np.mean(chosen_rew > reject_rew)),
            "reward_margin": float(np.mean(chosen_rew - reject_rew)),
            "grad_norm": gnorm,
        }

    def tree_ppo_step(self, batch: list[dict], old_logprobs: np.ndarray, ref_logprobs: np.ndarray,
                      lr: float, clip_eps: float = 0.2, kl_coef: float = 0.02, ent_coef: float = 0.01,
                      surrogate: str = "all_actions", max_grad_norm: float = 1.0) -> dict[str, float]:
        prompts = [r["prompt"] for r in batch]
        adv = np.array([r["advantages"] for r in batch], dtype=np.float64)      # (B, 3)
        mask = np.array([r["action_mask"] for r in batch], dtype=np.float64)    # (B, 3)
        w = np.array([r.get("weight", 1.0) for r in batch], dtype=np.float64)[:, None]  # (B, 1)
        B = len(batch)

        X = self.fe.encode_batch(prompts).astype(np.float64)
        logits = self._logits(X, self.W)
        u = _log_softmax_np(logits)
        probs = np.exp(u)
        u_old = old_logprobs.astype(np.float64)
        pi_old = np.exp(u_old)
        u_ref = ref_logprobs.astype(np.float64)

        ratios = np.exp(np.clip(u - u_old, -20.0, 20.0))
        clipped_ratios = np.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps)
        surr1 = ratios * adv
        surr2 = clipped_ratios * adv
        min_surr = np.minimum(surr1, surr2)

        if surrogate == "all_actions":
            act_weights = pi_old * mask
        elif surrogate == "uniform":
            denom = np.maximum(1.0, np.sum(mask, axis=-1, keepdims=True))
            act_weights = mask / denom
        else:
            raise ValueError(f"unknown Tree-PPO surrogate {surrogate!r}")

        policy_loss = -float(np.sum(w * act_weights * min_surr) / max(1, B))
        kl_per_state = np.sum(probs * (u - u_ref), axis=-1, keepdims=True)
        ent_per_state = -np.sum(probs * u, axis=-1, keepdims=True)
        kl_mean = float(np.mean(kl_per_state))
        ent_mean = float(np.mean(ent_per_state))
        total_loss = policy_loss + float(np.sum(w * (kl_coef * kl_per_state - ent_coef * ent_per_state)) / max(1, B))

        unclipped = ((adv > 0) & (ratios < 1.0 + clip_eps)) | ((adv < 0) & (ratios > 1.0 - clip_eps))
        grad_u_surr = np.where(unclipped, -w * act_weights * ratios * adv / max(1, B), 0.0)
        grad_z_surr = self._grad_logits_from_grad_logp(grad_u_surr, probs)
        grad_z_kl = (w / max(1, B)) * kl_coef * probs * ((u - u_ref) - kl_per_state)
        grad_z_ent = (w / max(1, B)) * ent_coef * probs * (u + ent_per_state)
        grad_z = (grad_z_surr + grad_z_kl + grad_z_ent) / self.temperature

        grad_W = X.T @ grad_z
        gnorm = self.opt_actor.step(self.W, grad_W, lr=lr, max_grad_norm=max_grad_norm)
        clip_frac = float(np.mean((np.abs(ratios - 1.0) > clip_eps)[mask > 0])) if np.any(mask > 0) else 0.0
        return {
            "loss": total_loss,
            "policy_loss": policy_loss,
            "kl": kl_mean,
            "entropy": ent_mean,
            "clip_frac": clip_frac,
            "grad_norm": gnorm,
        }

    def online_ppo_step(self, batch: list[Any], lr: float, clip_eps: float = 0.2, kl_coef: float = 0.02,
                        ent_coef: float = 0.01, vf_coef: float = 0.5, train_value: bool = True,
                        max_grad_norm: float = 1.0) -> dict[str, float]:
        prompts = [tr.prompt for tr in batch]
        act_idx = np.array([tr.action_idx for tr in batch], dtype=np.int64)
        u_old_act = np.array([tr.old_logprob for tr in batch], dtype=np.float64)
        adv = np.array([tr.advantage for tr in batch], dtype=np.float64)
        rets = np.array([tr.ret for tr in batch], dtype=np.float64)
        w = np.array([tr.weight for tr in batch], dtype=np.float64)
        B = len(batch)

        X = self.fe.encode_batch(prompts).astype(np.float64)
        logits = self._logits(X, self.W)
        u = _log_softmax_np(logits)
        probs = np.exp(u)
        if batch[0].ref_all_logprobs is not None:
            u_ref = np.array([tr.ref_all_logprobs for tr in batch], dtype=np.float64)
        else:
            u_ref = _log_softmax_np(self._logits(X, self.W_ref))

        idx = np.arange(B)
        u_act = u[idx, act_idx]
        ratios = np.exp(np.clip(u_act - u_old_act, -20.0, 20.0))
        clipped = np.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps)
        surr1 = ratios * adv
        surr2 = clipped * adv
        policy_loss = -float(np.sum(w * np.minimum(surr1, surr2)) / max(1, B))

        kl_vec = np.sum(probs * (u - u_ref), axis=-1)
        ent_vec = -np.sum(probs * u, axis=-1)
        vals = X @ self.v_w
        vf_loss = 0.5 * float(np.sum(w * ((vals - rets) ** 2)) / max(1, B)) if train_value else 0.0
        total_loss = policy_loss + float(np.sum(w * (kl_coef * kl_vec - ent_coef * ent_vec)) / max(1, B)) + vf_coef * vf_loss

        unclipped = ((adv > 0) & (ratios < 1.0 + clip_eps)) | ((adv < 0) & (ratios > 1.0 - clip_eps))
        grad_u = np.zeros_like(u)
        grad_u[idx, act_idx] = np.where(unclipped, -w * ratios * adv / max(1, B), 0.0)
        grad_z_surr = self._grad_logits_from_grad_logp(grad_u, probs)
        grad_z_kl = (w[:, None] / max(1, B)) * kl_coef * probs * ((u - u_ref) - kl_vec[:, None])
        grad_z_ent = (w[:, None] / max(1, B)) * ent_coef * probs * (u + ent_vec[:, None])
        grad_W = X.T @ ((grad_z_surr + grad_z_kl + grad_z_ent) / self.temperature)
        gnorm = self.opt_actor.step(self.W, grad_W, lr=lr, max_grad_norm=max_grad_norm)

        if train_value:
            grad_v = X.T @ (w * (vals - rets) / max(1, B))
            self.opt_critic.step(self.v_w, grad_v, lr=lr, max_grad_norm=max_grad_norm)

        return {
            "loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": vf_loss,
            "kl": float(np.mean(kl_vec)),
            "entropy": float(np.mean(ent_vec)),
            "clip_frac": float(np.mean(np.abs(ratios - 1.0) > clip_eps)),
            "grad_norm": gnorm,
        }

    def save(self, path: str | Path, extra_meta: dict | None = None) -> Path:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.savez(p / "weights.npz", W=self.W, W_ref=self.W_ref, v_w=self.v_w)
        meta = {
            "policy_type": "linear_softmax",
            "hash_dim": self.hash_dim,
            "temperature": self.temperature,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
            **(extra_meta or {}),
        }
        write_json(p / "policy_meta.json", meta)
        return p

    def load(self, path: str | Path) -> "LinearSoftmaxPolicy":
        p = Path(path)
        arr = np.load(p / "weights.npz")
        self.W = arr["W"].astype(np.float64)
        self.W_ref = arr["W_ref"].astype(np.float64) if "W_ref" in arr else self.W.copy()
        if "v_w" in arr:
            self.v_w = arr["v_w"].astype(np.float64)
        return self


# ============================================================================== PyTorch MLP Actor-Critic (Optional Torch Engine)
class TorchMLPPolicy(BaseDecisionPolicy):
    """Lightweight PyTorch MLP actor-critic over ``StateFeatureExtractor`` features (CPU or CUDA)."""

    name = "torch_mlp"

    def __init__(self, hash_dim: int = 512, hidden_dim: int = 128, temperature: float = 1.0,
                 weight_decay: float = 1e-4, device: str = "auto", seed: int = 0, **_):
        import copy
        import torch
        import torch.nn as nn

        self._torch = torch
        self._copy = copy
        self.hash_dim = int(hash_dim)
        self.hidden_dim = int(hidden_dim)
        self.temperature = float(temperature)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.fe = StateFeatureExtractor(hash_dim=self.hash_dim)

        self.actor = nn.Sequential(
            nn.Linear(self.fe.dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 3),
        ).to(self.device)
        self.critic = nn.Sequential(
            nn.Linear(self.fe.dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        ).to(self.device)
        self.ref_actor = copy.deepcopy(self.actor).to(self.device)
        for p in self.ref_actor.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=1e-3, weight_decay=self.weight_decay,
        )

    def _set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def _features(self, prompts: list[list[dict]]):
        X = self.fe.encode_batch(prompts)
        return self._torch.from_numpy(X).to(self.device)

    def predict_log_probs(self, prompts: list[list[dict]]) -> np.ndarray:
        torch = self._torch
        self.actor.eval()
        with torch.no_grad():
            X = self._features(prompts)
            u = torch.log_softmax(self.actor(X) / self.temperature, dim=-1)
            return u.cpu().numpy().astype(np.float32)

    def compute_ref_log_probs(self, prompts: list[list[dict]]) -> np.ndarray:
        torch = self._torch
        self.ref_actor.eval()
        with torch.no_grad():
            X = self._features(prompts)
            u = torch.log_softmax(self.ref_actor(X) / self.temperature, dim=-1)
            return u.cpu().numpy().astype(np.float32)

    def predict_values(self, prompts: list[list[dict]]) -> np.ndarray:
        torch = self._torch
        self.critic.eval()
        with torch.no_grad():
            X = self._features(prompts)
            return self.critic(X).squeeze(-1).cpu().numpy().astype(np.float32)

    def snapshot_reference(self) -> None:
        self.ref_actor = self._copy.deepcopy(self.actor).to(self.device)
        for p in self.ref_actor.parameters():
            p.requires_grad_(False)

    def sft_step(self, batch: list[dict], lr: float, max_grad_norm: float = 1.0) -> dict[str, float]:
        torch = self._torch
        self.actor.train()
        self._set_lr(lr)
        X = self._features([r["prompt"] for r in batch])
        y = torch.tensor([r["action_idx"] for r in batch], dtype=torch.long, device=self.device)
        w = torch.tensor([r.get("weight", 1.0) for r in batch], dtype=torch.float32, device=self.device)
        u = torch.log_softmax(self.actor(X) / self.temperature, dim=-1)
        nll = -u.gather(1, y.unsqueeze(1)).squeeze(1)
        loss = (w * nll).mean()
        self.optimizer.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad_norm))
        self.optimizer.step()
        acc = float((u.argmax(dim=-1) == y).float().mean().item())
        return {"loss": float(loss.item()), "acc": acc, "grad_norm": gnorm}

    def dpo_step(self, batch: list[dict], ref_logprobs: np.ndarray, lr: float, beta: float = 0.1,
                 loss_type: str = "dpo", label_smoothing: float = 0.0, nll_coef: float = 0.05,
                 max_grad_norm: float = 1.0) -> dict[str, float]:
        torch = self._torch
        import torch.nn.functional as F

        self.actor.train()
        self._set_lr(lr)
        X = self._features([r["prompt"] for r in batch])
        cw = torch.tensor([r["chosen_idx"] for r in batch], dtype=torch.long, device=self.device)
        rj = torch.tensor([r["rejected_idx"] for r in batch], dtype=torch.long, device=self.device)
        w = torch.tensor([r.get("weight", 1.0) for r in batch], dtype=torch.float32, device=self.device)
        u_ref = torch.from_numpy(ref_logprobs).to(self.device)

        u = torch.log_softmax(self.actor(X) / self.temperature, dim=-1)
        u_cw = u.gather(1, cw.unsqueeze(1)).squeeze(1)
        u_rj = u.gather(1, rj.unsqueeze(1)).squeeze(1)
        ur_cw = u_ref.gather(1, cw.unsqueeze(1)).squeeze(1)
        ur_rj = u_ref.gather(1, rj.unsqueeze(1)).squeeze(1)
        logratios = (u_cw - ur_cw) - (u_rj - ur_rj)
        if loss_type == "dpo":
            pref = -(1.0 - label_smoothing) * F.logsigmoid(beta * logratios) - label_smoothing * F.logsigmoid(-beta * logratios)
        elif loss_type == "ipo":
            pref = (logratios - 1.0 / (2.0 * max(beta, 1e-6))) ** 2
        else:
            raise ValueError(f"unknown DPO loss_type {loss_type!r}")
        loss = (w * (pref - nll_coef * u_cw)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad_norm))
        self.optimizer.step()
        margin = beta * logratios.detach()
        return {
            "loss": float(loss.item()),
            "pref_acc": float((margin > 0).float().mean().item()),
            "reward_margin": float(margin.mean().item()),
            "grad_norm": gnorm,
        }

    def tree_ppo_step(self, batch: list[dict], old_logprobs: np.ndarray, ref_logprobs: np.ndarray,
                      lr: float, clip_eps: float = 0.2, kl_coef: float = 0.02, ent_coef: float = 0.01,
                      surrogate: str = "all_actions", max_grad_norm: float = 1.0) -> dict[str, float]:
        torch = self._torch
        self.actor.train()
        self._set_lr(lr)
        X = self._features([r["prompt"] for r in batch])
        adv = torch.tensor([r["advantages"] for r in batch], dtype=torch.float32, device=self.device)
        mask = torch.tensor([r["action_mask"] for r in batch], dtype=torch.float32, device=self.device)
        w = torch.tensor([r.get("weight", 1.0) for r in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        u_old = torch.from_numpy(old_logprobs).to(self.device)
        u_ref = torch.from_numpy(ref_logprobs).to(self.device)

        u = torch.log_softmax(self.actor(X) / self.temperature, dim=-1)
        probs = u.exp()
        pi_old = u_old.exp()
        ratios = torch.exp(torch.clamp(u - u_old, -20.0, 20.0))
        surr = torch.minimum(ratios * adv, torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
        act_w = pi_old * mask if surrogate == "all_actions" else mask / torch.clamp(mask.sum(dim=-1, keepdim=True), min=1.0)
        pol_loss = -(w * act_w * surr).sum(dim=-1).mean()
        kl = (probs * (u - u_ref)).sum(dim=-1)
        ent = -(probs * u).sum(dim=-1)
        loss = pol_loss + (w.squeeze(1) * (kl_coef * kl - ent_coef * ent)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad_norm))
        self.optimizer.step()
        clip_frac = float(((ratios - 1.0).abs() > clip_eps)[mask > 0].float().mean().item()) if (mask > 0).any() else 0.0
        return {
            "loss": float(loss.item()), "policy_loss": float(pol_loss.item()),
            "kl": float(kl.mean().item()), "entropy": float(ent.mean().item()),
            "clip_frac": clip_frac, "grad_norm": gnorm,
        }

    def online_ppo_step(self, batch: list[Any], lr: float, clip_eps: float = 0.2, kl_coef: float = 0.02,
                        ent_coef: float = 0.01, vf_coef: float = 0.5, train_value: bool = True,
                        max_grad_norm: float = 1.0) -> dict[str, float]:
        torch = self._torch
        self.actor.train()
        self.critic.train()
        self._set_lr(lr)
        X = self._features([tr.prompt for tr in batch])
        act_idx = torch.tensor([tr.action_idx for tr in batch], dtype=torch.long, device=self.device)
        u_old_act = torch.tensor([tr.old_logprob for tr in batch], dtype=torch.float32, device=self.device)
        adv = torch.tensor([tr.advantage for tr in batch], dtype=torch.float32, device=self.device)
        rets = torch.tensor([tr.ret for tr in batch], dtype=torch.float32, device=self.device)
        w = torch.tensor([tr.weight for tr in batch], dtype=torch.float32, device=self.device)
        if batch[0].ref_all_logprobs is not None:
            u_ref = torch.tensor([tr.ref_all_logprobs for tr in batch], dtype=torch.float32, device=self.device)
        else:
            with torch.no_grad():
                u_ref = torch.log_softmax(self.ref_actor(X) / self.temperature, dim=-1)

        u = torch.log_softmax(self.actor(X) / self.temperature, dim=-1)
        probs = u.exp()
        u_act = u.gather(1, act_idx.unsqueeze(1)).squeeze(1)
        ratios = torch.exp(torch.clamp(u_act - u_old_act, -20.0, 20.0))
        surr = torch.minimum(ratios * adv, torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
        pol_loss = -(w * surr).mean()
        kl = (probs * (u - u_ref)).sum(dim=-1)
        ent = -(probs * u).sum(dim=-1)
        vals = self.critic(X).squeeze(-1)
        vf_loss = 0.5 * (w * (vals - rets) ** 2).mean() if train_value else torch.tensor(0.0, device=self.device)
        loss = pol_loss + (w * (kl_coef * kl - ent_coef * ent)).mean() + vf_coef * vf_loss

        self.optimizer.zero_grad()
        loss.backward()
        params = list(self.actor.parameters()) + (list(self.critic.parameters()) if train_value else [])
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
        self.optimizer.step()
        return {
            "loss": float(loss.item()), "policy_loss": float(pol_loss.item()),
            "value_loss": float(vf_loss.item()), "kl": float(kl.mean().item()),
            "entropy": float(ent.mean().item()),
            "clip_frac": float(((ratios - 1.0).abs() > clip_eps).float().mean().item()),
            "grad_norm": gnorm,
        }

    def save(self, path: str | Path, extra_meta: dict | None = None) -> Path:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self._torch.save(
            {"actor": self.actor.state_dict(), "ref_actor": self.ref_actor.state_dict(), "critic": self.critic.state_dict()},
            p / "model.pt",
        )
        write_json(p / "policy_meta.json", {
            "policy_type": "torch_mlp", "hash_dim": self.hash_dim, "hidden_dim": self.hidden_dim,
            "temperature": self.temperature, "weight_decay": self.weight_decay, "seed": self.seed,
            **(extra_meta or {}),
        })
        return p

    def load(self, path: str | Path) -> "TorchMLPPolicy":
        p = Path(path)
        ckpt = self._torch.load(p / "model.pt", map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.ref_actor.load_state_dict(ckpt["ref_actor"])
        self.critic.load_state_dict(ckpt["critic"])
        return self


# ============================================================================== Production HuggingFace CausalLM + PEFT LoRA Policy
class HFDecisionPolicy(BaseDecisionPolicy):
    """HuggingFace CausalLM + optional PEFT LoRA policy with exact 3-way token-sequence log-probs.

    Designed for Qwen2.5-7B-Instruct, Qwen3-8B, Llama-3, and compatible chat models:
      - Exact multi-token continuation log-likelihoods over ``("NO_COMM", "ASK_B", "ASK_C")``
      - Micro-batched gradient accumulation so large batch sizes fit on a single GPU
      - Zero-VRAM reference policy & clean ``act`` execution via PEFT ``disable_adapter()``
      - Optional ``float32`` value head on the final prompt hidden state for online GAE PPO
    """

    name = "hf"

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer_name_or_path: str | None = None,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: list[str] | str = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        init_adapter_path: str | None = None,
        merge_init_adapter: bool = True,
        load_in_4bit: str | bool = "auto",
        dtype: str = "auto",
        device: str = "auto",
        attn_implementation: str | None = None,
        gradient_checkpointing: bool = True,
        max_length: int = 1536,
        micro_batch_size: int = 2,
        temperature: float = 1.0,
        weight_decay: float = 0.01,
        append_eos: bool = True,
        enable_thinking: bool = False,
        act_mode: str = "base_adapter_off",   # "base_adapter_off" | "policy" | "fallback"
        use_value_head: bool = False,
        trust_remote_code: bool = True,
        seed: int = 0,
        **_,
    ):
        import copy
        import torch
        import torch.nn as nn
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self._torch = torch
        self._nn = nn
        self._copy = copy
        torch.manual_seed(seed)

        self.model_name_or_path = model_name_or_path
        self.tokenizer_name_or_path = tokenizer_name_or_path or model_name_or_path
        self.use_lora = bool(use_lora)
        self.lora_cfg_dict = {
            "r": int(lora_r),
            "lora_alpha": int(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "target_modules": list(lora_target_modules) if isinstance(lora_target_modules, (list, tuple)) else lora_target_modules,
        }
        self.dtype_name = dtype
        self.max_length = int(max_length)
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.temperature = float(temperature)
        self.weight_decay = float(weight_decay)
        self.append_eos = bool(append_eos)
        self.enable_thinking = bool(enable_thinking)
        self.act_mode = act_mode
        self.use_value_head = bool(use_value_head)
        self.trust_remote_code = bool(trust_remote_code)
        self.seed = int(seed)
        self.name = f"hf:{Path(model_name_or_path).name}"

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if dtype == "bf16":
            torch_dtype = torch.bfloat16
        elif dtype == "fp16":
            torch_dtype = torch.float16
        elif dtype == "fp32":
            torch_dtype = torch.float32
        else:
            if self.device.type == "cuda":
                torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                torch_dtype = torch.float32
        self.torch_dtype = torch_dtype

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name_or_path, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Auto-detect 4-bit NF4 QLoRA when running a >=7B model on <22GB vGPU (e.g. GRID A100X-10C 10GB)
        use_4bit = False
        if load_in_4bit == "auto":
            if self.device.type == "cuda" and self.use_lora:
                vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
                if vram_gb < 22.0:
                    try:
                        import bitsandbytes  # noqa: F401
                        use_4bit = True
                        if vram_gb < 14.0:
                            self.micro_batch_size = 1
                    except ImportError:
                        use_4bit = False
        else:
            use_4bit = bool(load_in_4bit)
        self.use_4bit = use_4bit

        model_kw: dict[str, Any] = {"torch_dtype": torch_dtype, "trust_remote_code": trust_remote_code}
        if attn_implementation:
            model_kw["attn_implementation"] = attn_implementation
        if use_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore

            model_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            model_kw["device_map"] = {"": self.device.index or 0}

        base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kw)
        if use_4bit:
            if torch_dtype == torch.bfloat16:
                # Native bfloat16 (e.g. A100) has fp32 exponent range: keep embed_tokens & lm_head in bf16
                # instead of prepare_model_for_kbit_training's fp32 upcast (+2.32 GiB static / +4.64 GiB peak on Qwen3-8B).
                for param in base_model.parameters():
                    param.requires_grad = False
            else:
                from peft import prepare_model_for_kbit_training  # type: ignore

                base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=gradient_checkpointing)

        self._has_ref_adapter = False
        if init_adapter_path:
            from peft import PeftModel  # type: ignore

            adj_path = Path(init_adapter_path)
            if not (adj_path / "adapter_config.json").exists() and (adj_path / "default" / "adapter_config.json").exists():
                adj_path = adj_path / "default"
            if use_4bit or not merge_init_adapter:
                # Keep frozen "ref" adapter + trainable "default" adapter on the same base model (0 extra base VRAM!)
                self.model = PeftModel.from_pretrained(base_model, str(adj_path), adapter_name="default", is_trainable=True)
                if merge_init_adapter:
                    self.model.load_adapter(str(adj_path), adapter_name="ref", is_trainable=False)
                    self._has_ref_adapter = True
                self.model.set_adapter("default")
                base_model = None
            else:
                peft_loaded = PeftModel.from_pretrained(base_model, str(adj_path), is_trainable=False)
                base_model = peft_loaded.merge_and_unload()

        if base_model is not None:
            if self.use_lora:
                from peft import LoraConfig, get_peft_model  # type: ignore

                lcfg = LoraConfig(
                    r=self.lora_cfg_dict["r"],
                    lora_alpha=self.lora_cfg_dict["lora_alpha"],
                    lora_dropout=self.lora_cfg_dict["lora_dropout"],
                    target_modules=self.lora_cfg_dict["target_modules"],
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.model = get_peft_model(base_model, lcfg)
            else:
                self.model = base_model

        if gradient_checkpointing and (not use_4bit or torch_dtype == torch.bfloat16):
            try:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
        if hasattr(self.model, "config"):
            self.model.config.use_cache = False

        if not use_4bit:
            self.model.to(self.device)
        self.ref_model = None

        hidden_size = getattr(self.model.config, "hidden_size", None) or getattr(
            getattr(self.model.config, "text_config", None), "hidden_size", 4096
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.Tanh(),
            nn.Linear(hidden_size // 4, 1),
        ).to(self.device, dtype=torch.float32)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad] + list(self.value_head.parameters())
        self.optimizer = torch.optim.AdamW(trainable_params, lr=5e-5, weight_decay=self.weight_decay)

    def _set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    @contextlib.contextmanager
    def _ref_context(self):
        if self._has_ref_adapter and hasattr(self.model, "set_adapter"):
            self.model.set_adapter("ref")
            try:
                yield self.model
            finally:
                self.model.set_adapter("default")
        elif self.use_lora and hasattr(self.model, "disable_adapter"):
            with self.model.disable_adapter():
                yield self.model
        elif self.ref_model is not None:
            yield self.ref_model
        else:
            yield self.model

    def snapshot_reference(self) -> None:
        if self.use_lora and (self.use_4bit or self._has_ref_adapter):
            from peft import LoraConfig  # type: ignore

            if not self._has_ref_adapter:
                lcfg = LoraConfig(
                    r=self.lora_cfg_dict["r"],
                    lora_alpha=self.lora_cfg_dict["lora_alpha"],
                    lora_dropout=0.0,
                    target_modules=self.lora_cfg_dict["target_modules"],
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.model.add_adapter("ref", lcfg)
                self._has_ref_adapter = True
            named_params = dict(self.model.named_parameters())
            with self._torch.no_grad():
                for name, p_def in named_params.items():
                    if ".default." in name:
                        ref_name = name.replace(".default.", ".ref.")
                        if ref_name in named_params:
                            named_params[ref_name].copy_(p_def.data)
                            named_params[ref_name].requires_grad_(False)
            self.model.set_adapter("default")
        elif self.use_lora and hasattr(self.model, "merge_and_unload"):
            from peft import LoraConfig, get_peft_model  # type: ignore

            merged = self.model.merge_and_unload()
            lcfg = LoraConfig(
                r=self.lora_cfg_dict["r"],
                lora_alpha=self.lora_cfg_dict["lora_alpha"],
                lora_dropout=self.lora_cfg_dict["lora_dropout"],
                target_modules=self.lora_cfg_dict["target_modules"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(merged, lcfg).to(self.device)
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            trainable = [p for p in self.model.parameters() if p.requires_grad] + list(self.value_head.parameters())
            self.optimizer = self._torch.optim.AdamW(trainable, lr=5e-5, weight_decay=self.weight_decay)
        else:
            self.ref_model = self._copy.deepcopy(self.model).eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

    def _render_prompt(self, messages: list[dict]) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return CommunicationTask.render_prompt(messages) + "\n"

    def _encode_pair(self, prompt_text: str, label: str) -> tuple[list[int], int]:
        p_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = self.tokenizer.encode(prompt_text + label, add_special_tokens=False)
        if self.append_eos and self.tokenizer.eos_token_id is not None:
            full_ids = full_ids + [self.tokenizer.eos_token_id]
        lcp = 0
        lim = min(len(p_ids), len(full_ids))
        while lcp < lim and p_ids[lcp] == full_ids[lcp]:
            lcp += 1
        target_len = max(1, len(full_ids) - lcp)
        if len(full_ids) > self.max_length:
            drop = len(full_ids) - self.max_length
            full_ids = full_ids[drop:]
            lcp = max(1, lcp - drop)
        else:
            lcp = max(1, len(full_ids) - target_len)
        return full_ids, lcp

    def _score_candidates(self, prompts: list[list[dict]], candidates: list[list[str]], model_obj=None):
        """Return tensor of shape ``(B, K)`` of exact continuation log-likelihoods in float32."""
        torch = self._torch
        import torch.nn.functional as F

        mdl = model_obj or self.model
        B = len(prompts)
        K = len(candidates[0])
        seqs: list[list[int]] = []
        starts: list[int] = []
        for p_msgs, cands in zip(prompts, candidates):
            ptext = self._render_prompt(p_msgs)
            for c in cands:
                ids, st = self._encode_pair(ptext, c)
                seqs.append(ids)
                starts.append(st)

        max_len = max(len(s) for s in seqs)
        j_start = max(0, min(st - 1 for st in starts))
        keep_n = max(2, max_len - j_start)
        pad_id = int(self.tokenizer.pad_token_id)
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
        tail_mask = torch.zeros((len(seqs), keep_n - 1), dtype=torch.float32, device=self.device)

        for row_i, (ids, st) in enumerate(zip(seqs, starts)):
            L = len(ids)
            input_ids[row_i, :L] = torch.tensor(ids, dtype=torch.long, device=self.device)
            attn_mask[row_i, :L] = 1
            # logits[:, j] predicts input_ids[:, j + 1]; slice only tail positions [j_start .. max_len - 2]
            tail_mask[row_i, (st - 1 - j_start) : (L - 1 - j_start)] = 1.0

        try:
            outputs = mdl(input_ids=input_ids, attention_mask=attn_mask, logits_to_keep=keep_n)
        except TypeError:
            outputs = mdl(input_ids=input_ids, attention_mask=attn_mask)

        if outputs.logits.shape[1] == keep_n:
            tail_logits = outputs.logits[:, :-1, :].float()
        else:
            tail_logits = outputs.logits[:, j_start : max_len - 1, :].float()

        tail_targets = input_ids[:, j_start + 1 : max_len]
        log_probs = F.log_softmax(tail_logits, dim=-1)
        token_lp = log_probs.gather(-1, tail_targets.unsqueeze(-1)).squeeze(-1)
        seq_lp = (token_lp * tail_mask).sum(dim=-1)
        return seq_lp.view(B, K)

    def _forward_3way_and_raw(self, prompts: list[list[dict]], model_obj=None):
        cands = [list(ACTIONS) for _ in prompts]
        raw_ll = self._score_candidates(prompts, cands, model_obj=model_obj)  # (B, 3)
        u = self._torch.log_softmax(raw_ll / self.temperature, dim=-1)
        return u, raw_ll

    def predict_log_probs(self, prompts: list[list[dict]]) -> np.ndarray:
        torch = self._torch
        if not prompts:
            return np.zeros((0, 3), dtype=np.float32)
        self.model.eval()
        chunks = []
        with torch.no_grad():
            for st in range(0, len(prompts), self.micro_batch_size):
                u, _ = self._forward_3way_and_raw(prompts[st : st + self.micro_batch_size])
                chunks.append(u.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    def compute_ref_log_probs(self, prompts: list[list[dict]]) -> np.ndarray:
        torch = self._torch
        if not prompts:
            return np.zeros((0, 3), dtype=np.float32)
        self.model.eval()
        chunks = []
        with torch.no_grad(), self._ref_context() as ref_mdl:
            for st in range(0, len(prompts), self.micro_batch_size):
                u, _ = self._forward_3way_and_raw(prompts[st : st + self.micro_batch_size], model_obj=ref_mdl)
                chunks.append(u.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    def _forward_values(self, prompts: list[list[dict]]):
        torch = self._torch
        texts = [self._render_prompt(p) for p in prompts]
        enc_list = [self.tokenizer.encode(t, add_special_tokens=False)[-self.max_length :] for t in texts]
        max_len = max(len(x) for x in enc_list)
        pad_id = int(self.tokenizer.pad_token_id)
        input_ids = torch.full((len(enc_list), max_len), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((len(enc_list), max_len), dtype=torch.long, device=self.device)
        last_idx = []
        for i, ids in enumerate(enc_list):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=self.device)
            attn_mask[i, :L] = 1
            last_idx.append(L - 1)
        try:
            out = self.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, logits_to_keep=1)
        except TypeError:
            out = self.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        h_last = out.hidden_states[-1][torch.arange(len(enc_list), device=self.device), torch.tensor(last_idx, device=self.device)].float()
        return self.value_head(h_last).squeeze(-1)

    def predict_values(self, prompts: list[list[dict]]) -> np.ndarray:
        torch = self._torch
        if not prompts:
            return np.zeros((0,), dtype=np.float32)
        self.model.eval()
        self.value_head.eval()
        vals = []
        with torch.no_grad():
            for st in range(0, len(prompts), self.micro_batch_size):
                v = self._forward_values(prompts[st : st + self.micro_batch_size])
                vals.append(v.cpu().numpy().astype(np.float32))
        return np.concatenate(vals, axis=0)

    def sft_step(self, batch: list[dict], lr: float, max_grad_norm: float = 1.0,
                 token_anchor_coef: float = 0.2) -> dict[str, float]:
        torch = self._torch
        self.model.train()
        self._set_lr(lr)
        self.optimizer.zero_grad()
        B = max(1, len(batch))
        tot_loss, tot_correct = 0.0, 0
        for st in range(0, len(batch), self.micro_batch_size):
            sub = batch[st : st + self.micro_batch_size]
            y = torch.tensor([r["action_idx"] for r in sub], dtype=torch.long, device=self.device)
            w = torch.tensor([r.get("weight", 1.0) for r in sub], dtype=torch.float32, device=self.device)
            u, raw_ll = self._forward_3way_and_raw([r["prompt"] for r in sub])
            ce_3way = -u.gather(1, y.unsqueeze(1)).squeeze(1)
            tok_nll = -raw_ll.gather(1, y.unsqueeze(1)).squeeze(1)
            chunk_loss = (w * (ce_3way + token_anchor_coef * tok_nll)).sum() / B
            chunk_loss.backward()
            tot_loss += float(chunk_loss.detach().item())
            tot_correct += int((u.detach().argmax(dim=-1) == y).sum().item())

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm))
        self.optimizer.step()
        return {"loss": tot_loss, "acc": tot_correct / B, "grad_norm": gnorm}

    def dpo_step(self, batch: list[dict], ref_logprobs: np.ndarray, lr: float, beta: float = 0.1,
                 loss_type: str = "dpo", label_smoothing: float = 0.0, nll_coef: float = 0.05,
                 max_grad_norm: float = 1.0) -> dict[str, float]:
        torch = self._torch
        import torch.nn.functional as F

        self.model.train()
        self._set_lr(lr)
        self.optimizer.zero_grad()
        B = max(1, len(batch))
        tot_loss, tot_acc, tot_margin = 0.0, 0.0, 0.0
        for st in range(0, len(batch), self.micro_batch_size):
            sub = batch[st : st + self.micro_batch_size]
            cw = torch.tensor([r["chosen_idx"] for r in sub], dtype=torch.long, device=self.device)
            rj = torch.tensor([r["rejected_idx"] for r in sub], dtype=torch.long, device=self.device)
            w = torch.tensor([r.get("weight", 1.0) for r in sub], dtype=torch.float32, device=self.device)
            u_ref = torch.from_numpy(ref_logprobs[st : st + len(sub)]).to(self.device)

            u, raw_ll = self._forward_3way_and_raw([r["prompt"] for r in sub])
            u_cw = u.gather(1, cw.unsqueeze(1)).squeeze(1)
            u_rj = u.gather(1, rj.unsqueeze(1)).squeeze(1)
            ur_cw = u_ref.gather(1, cw.unsqueeze(1)).squeeze(1)
            ur_rj = u_ref.gather(1, rj.unsqueeze(1)).squeeze(1)
            logratios = (u_cw - ur_cw) - (u_rj - ur_rj)
            if loss_type == "dpo":
                pref = -(1.0 - label_smoothing) * F.logsigmoid(beta * logratios) - label_smoothing * F.logsigmoid(-beta * logratios)
            elif loss_type == "ipo":
                pref = (logratios - 1.0 / (2.0 * max(beta, 1e-6))) ** 2
            else:
                raise ValueError(f"unknown DPO loss_type {loss_type!r}")
            raw_cw_nll = -raw_ll.gather(1, cw.unsqueeze(1)).squeeze(1)
            chunk_loss = (w * (pref + nll_coef * raw_cw_nll)).sum() / B
            chunk_loss.backward()

            m = (beta * logratios.detach())
            tot_loss += float(chunk_loss.detach().item())
            tot_acc += float((m > 0).float().sum().item())
            tot_margin += float(m.sum().item())

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm))
        self.optimizer.step()
        return {"loss": tot_loss, "pref_acc": tot_acc / B, "reward_margin": tot_margin / B, "grad_norm": gnorm}

    def tree_ppo_step(self, batch: list[dict], old_logprobs: np.ndarray, ref_logprobs: np.ndarray,
                      lr: float, clip_eps: float = 0.2, kl_coef: float = 0.02, ent_coef: float = 0.01,
                      surrogate: str = "all_actions", max_grad_norm: float = 1.0) -> dict[str, float]:
        torch = self._torch
        self.model.train()
        self._set_lr(lr)
        self.optimizer.zero_grad()
        B = max(1, len(batch))
        tot_loss, tot_pol, tot_kl, tot_ent, tot_clip, n_masked = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        for st in range(0, len(batch), self.micro_batch_size):
            sub = batch[st : st + self.micro_batch_size]
            adv = torch.tensor([r["advantages"] for r in sub], dtype=torch.float32, device=self.device)
            mask = torch.tensor([r["action_mask"] for r in sub], dtype=torch.float32, device=self.device)
            w = torch.tensor([r.get("weight", 1.0) for r in sub], dtype=torch.float32, device=self.device).unsqueeze(1)
            u_old = torch.from_numpy(old_logprobs[st : st + len(sub)]).to(self.device)
            u_ref = torch.from_numpy(ref_logprobs[st : st + len(sub)]).to(self.device)

            u, _ = self._forward_3way_and_raw([r["prompt"] for r in sub])
            probs = u.exp()
            pi_old = u_old.exp()
            ratios = torch.exp(torch.clamp(u - u_old, -20.0, 20.0))
            surr = torch.minimum(ratios * adv, torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
            act_w = pi_old * mask if surrogate == "all_actions" else mask / torch.clamp(mask.sum(dim=-1, keepdim=True), min=1.0)

            pol_chunk = -(w * act_w * surr).sum() / B
            kl = (probs * (u - u_ref)).sum(dim=-1)
            ent = -(probs * u).sum(dim=-1)
            reg_chunk = (w.squeeze(1) * (kl_coef * kl - ent_coef * ent)).sum() / B
            chunk_loss = pol_chunk + reg_chunk
            chunk_loss.backward()

            tot_loss += float(chunk_loss.detach().item())
            tot_pol += float(pol_chunk.detach().item())
            tot_kl += float(kl.detach().sum().item())
            tot_ent += float(ent.detach().sum().item())
            valid = mask > 0
            if valid.any():
                tot_clip += float(((ratios.detach() - 1.0).abs() > clip_eps)[valid].float().sum().item())
                n_masked += int(valid.sum().item())

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm))
        self.optimizer.step()
        return {
            "loss": tot_loss, "policy_loss": tot_pol, "kl": tot_kl / B,
            "entropy": tot_ent / B, "clip_frac": tot_clip / max(1, n_masked), "grad_norm": gnorm,
        }

    def online_ppo_step(self, batch: list[Any], lr: float, clip_eps: float = 0.2, kl_coef: float = 0.02,
                        ent_coef: float = 0.01, vf_coef: float = 0.5, train_value: bool = True,
                        max_grad_norm: float = 1.0) -> dict[str, float]:
        torch = self._torch
        self.model.train()
        if train_value:
            self.value_head.train()
        self._set_lr(lr)
        self.optimizer.zero_grad()
        B = max(1, len(batch))
        tot_loss, tot_pol, tot_vf, tot_kl, tot_ent, tot_clip = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        for st in range(0, len(batch), self.micro_batch_size):
            sub = batch[st : st + self.micro_batch_size]
            prompts = [tr.prompt for tr in sub]
            act_idx = torch.tensor([tr.action_idx for tr in sub], dtype=torch.long, device=self.device)
            u_old_act = torch.tensor([tr.old_logprob for tr in sub], dtype=torch.float32, device=self.device)
            adv = torch.tensor([tr.advantage for tr in sub], dtype=torch.float32, device=self.device)
            rets = torch.tensor([tr.ret for tr in sub], dtype=torch.float32, device=self.device)
            w = torch.tensor([tr.weight for tr in sub], dtype=torch.float32, device=self.device)

            if sub[0].ref_all_logprobs is not None:
                u_ref = torch.tensor([tr.ref_all_logprobs for tr in sub], dtype=torch.float32, device=self.device)
            else:
                with torch.no_grad(), self._ref_context() as ref_mdl:
                    u_ref, _ = self._forward_3way_and_raw(prompts, model_obj=ref_mdl)

            u, _ = self._forward_3way_and_raw(prompts)
            probs = u.exp()
            u_act = u.gather(1, act_idx.unsqueeze(1)).squeeze(1)
            ratios = torch.exp(torch.clamp(u_act - u_old_act, -20.0, 20.0))
            surr = torch.minimum(ratios * adv, torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
            pol_chunk = -(w * surr).sum() / B
            kl = (probs * (u - u_ref)).sum(dim=-1)
            ent = -(probs * u).sum(dim=-1)
            reg_chunk = (w * (kl_coef * kl - ent_coef * ent)).sum() / B

            if train_value:
                vals = self._forward_values(prompts)
                vf_chunk = 0.5 * (w * ((vals - rets) ** 2)).sum() / B
            else:
                vf_chunk = torch.tensor(0.0, device=self.device)

            chunk_loss = pol_chunk + reg_chunk + vf_coef * vf_chunk
            chunk_loss.backward()

            tot_loss += float(chunk_loss.detach().item())
            tot_pol += float(pol_chunk.detach().item())
            tot_vf += float(vf_chunk.detach().item())
            tot_kl += float(kl.detach().sum().item())
            tot_ent += float(ent.detach().sum().item())
            tot_clip += float(((ratios.detach() - 1.0).abs() > clip_eps).float().sum().item())

        params = [p for p in self.model.parameters() if p.requires_grad] + (
            list(self.value_head.parameters()) if train_value else []
        )
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
        self.optimizer.step()
        return {
            "loss": tot_loss, "policy_loss": tot_pol, "value_loss": tot_vf,
            "kl": tot_kl / B, "entropy": tot_ent / B, "clip_frac": tot_clip / B, "grad_norm": gnorm,
        }

    def generate_actions(self, reqs: list[Request], fallback_backend: Backend | None = None) -> list[Response]:
        if self.act_mode == "fallback" and fallback_backend is not None:
            return fallback_backend.batch(reqs)
        torch = self._torch
        self.model.eval()
        outs: list[Response] = []
        ctx = self._ref_context() if self.act_mode == "base_adapter_off" else contextlib.nullcontext(self.model)
        orig_pad_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        try:
            with torch.no_grad(), ctx as gen_mdl:
                for st in range(0, len(reqs), self.micro_batch_size):
                    sub = reqs[st : st + self.micro_batch_size]
                    texts = [self._render_prompt(r.messages) for r in sub]
                    enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length).to(self.device)
                    max_new = max(r.max_tokens for r in sub)
                    temp = sub[0].temperature if sub[0].temperature is not None else 0.3
                    do_sample = temp > 0.0
                    gen_kw: dict[str, Any] = {
                        "max_new_tokens": max_new,
                        "pad_token_id": self.tokenizer.pad_token_id,
                        "eos_token_id": self.tokenizer.eos_token_id,
                        "do_sample": do_sample,
                    }
                    if do_sample:
                        gen_kw["temperature"] = temp
                    gen_ids = gen_mdl.generate(**enc, **gen_kw)
                    prompt_len = enc["input_ids"].shape[1]
                    for row_i in range(len(sub)):
                        txt = self.tokenizer.decode(gen_ids[row_i, prompt_len:], skip_special_tokens=True)
                        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
                        outs.append(Response(text=txt))
        finally:
            self.tokenizer.padding_side = orig_pad_side
        return outs

    def save(self, path: str | Path, extra_meta: dict | None = None) -> Path:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        if self._has_ref_adapter and hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(p / "adapter_or_model", selected_adapters=["default"])
            sub_def = p / "adapter_or_model" / "default"
            if sub_def.is_dir() and (sub_def / "adapter_config.json").exists():
                import shutil
                for item in sub_def.iterdir():
                    shutil.move(str(item), str(p / "adapter_or_model" / item.name))
                sub_def.rmdir()
        else:
            self.model.save_pretrained(p / "adapter_or_model")
        self.tokenizer.save_pretrained(p / "tokenizer")
        self._torch.save(self.value_head.state_dict(), p / "value_head.pt")
        write_json(p / "policy_meta.json", {
            "policy_type": "hf",
            "model_name_or_path": self.model_name_or_path,
            "tokenizer_name_or_path": str(p / "tokenizer"),
            "use_lora": self.use_lora,
            "lora_cfg": self.lora_cfg_dict,
            "dtype": self.dtype_name,
            "max_length": self.max_length,
            "micro_batch_size": self.micro_batch_size,
            "temperature": self.temperature,
            "weight_decay": self.weight_decay,
            "append_eos": self.append_eos,
            "enable_thinking": self.enable_thinking,
            "act_mode": self.act_mode,
            "use_value_head": self.use_value_head,
            "trust_remote_code": self.trust_remote_code,
            "seed": self.seed,
            **(extra_meta or {}),
        })
        return p

    def load(self, path: str | Path) -> "HFDecisionPolicy":
        p = Path(path)
        vh_path = p / "value_head.pt"
        if vh_path.exists():
            self.value_head.load_state_dict(self._torch.load(vh_path, map_location=self.device))
        return self


# ============================================================================== Factory & Checkpoint Loader
def build_policy(model_cfg: dict, seed: int = 0) -> BaseDecisionPolicy:
    cfg = dict(model_cfg or {})
    init_from = cfg.pop("init_from", None)
    ptype = cfg.pop("type", "linear_softmax")

    if init_from:
        ckpt_dir = Path(init_from)
        meta_file = ckpt_dir / "policy_meta.json"
        if meta_file.exists():
            meta = read_json(meta_file)
            if meta["policy_type"] == "hf":
                # Load SFT/prior adapter and optionally merge it so pi_ref = pi_init!
                merge_init = cfg.pop("merge_init_adapter", True)
                pol = HFDecisionPolicy(
                    model_name_or_path=cfg.pop("model_name_or_path", meta["model_name_or_path"]),
                    tokenizer_name_or_path=cfg.pop("tokenizer_name_or_path", meta.get("tokenizer_name_or_path")),
                    use_lora=cfg.pop("use_lora", meta.get("use_lora", True)),
                    init_adapter_path=str(ckpt_dir / "adapter_or_model") if meta.get("use_lora", True) else None,
                    merge_init_adapter=merge_init,
                    seed=seed,
                    **cfg,
                )
                if not meta.get("use_lora", True):
                    # Full fine-tune checkpoint was saved directly to adapter_or_model
                    pol = HFDecisionPolicy(
                        model_name_or_path=str(ckpt_dir / "adapter_or_model"),
                        tokenizer_name_or_path=cfg.pop("tokenizer_name_or_path", meta.get("tokenizer_name_or_path")),
                        use_lora=False,
                        seed=seed,
                        **cfg,
                    )
                pol.load(ckpt_dir)
                return pol
            loaded = load_policy_from_checkpoint(ckpt_dir)
            loaded.snapshot_reference()
            return loaded

    if ptype == "linear_softmax":
        return LinearSoftmaxPolicy(seed=seed, **cfg)
    if ptype == "torch_mlp":
        return TorchMLPPolicy(seed=seed, **cfg)
    if ptype == "hf":
        return HFDecisionPolicy(seed=seed, **cfg)
    raise ValueError(f"unknown model.type {ptype!r}; choose from 'hf', 'torch_mlp', 'linear_softmax'")


def load_policy_from_checkpoint(path: str | Path, **overrides) -> BaseDecisionPolicy:
    p = Path(path)
    meta = read_json(p / "policy_meta.json")
    ptype = meta["policy_type"]
    if ptype == "linear_softmax":
        pol = LinearSoftmaxPolicy(
            hash_dim=meta.get("hash_dim", 512),
            temperature=overrides.get("temperature", meta.get("temperature", 1.0)),
            weight_decay=meta.get("weight_decay", 1e-4),
            seed=meta.get("seed", 0),
        )
        return pol.load(p)
    if ptype == "torch_mlp":
        pol = TorchMLPPolicy(
            hash_dim=meta.get("hash_dim", 512),
            hidden_dim=meta.get("hidden_dim", 128),
            temperature=overrides.get("temperature", meta.get("temperature", 1.0)),
            weight_decay=meta.get("weight_decay", 1e-4),
            device=overrides.get("device", "auto"),
            seed=meta.get("seed", 0),
        )
        return pol.load(p)
    if ptype == "hf":
        lora_cfg = meta.get("lora_cfg", {})
        use_lora = meta.get("use_lora", True)
        pol = HFDecisionPolicy(
            model_name_or_path=meta["model_name_or_path"] if use_lora else str(p / "adapter_or_model"),
            tokenizer_name_or_path=meta.get("tokenizer_name_or_path"),
            use_lora=use_lora,
            lora_r=lora_cfg.get("r", 16),
            lora_alpha=lora_cfg.get("lora_alpha", 32),
            lora_dropout=lora_cfg.get("lora_dropout", 0.05),
            lora_target_modules=lora_cfg.get("target_modules", ("q_proj", "k_proj", "v_proj", "o_proj")),
            init_adapter_path=str(p / "adapter_or_model") if use_lora else None,
            merge_init_adapter=False,
            dtype=overrides.get("dtype", meta.get("dtype", "auto")),
            device=overrides.get("device", "auto"),
            max_length=overrides.get("max_length", meta.get("max_length", 1536)),
            micro_batch_size=overrides.get("micro_batch_size", meta.get("micro_batch_size", 4)),
            temperature=overrides.get("temperature", meta.get("temperature", 1.0)),
            append_eos=meta.get("append_eos", True),
            enable_thinking=meta.get("enable_thinking", False),
            act_mode=overrides.get("act_mode", meta.get("act_mode", "base_adapter_off")),
            use_value_head=meta.get("use_value_head", False),
            trust_remote_code=meta.get("trust_remote_code", True),
            seed=meta.get("seed", 0),
        )
        return pol.load(p)
    raise ValueError(f"unknown checkpoint policy_type {ptype!r}")
