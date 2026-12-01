"""RL helpers (spec §5, §11): single/vectorized reset-step environments and stratified batching.

``CommEnv`` and ``VecCommEnv`` let PPO roll out or evaluate a communication-decision policy:
the policy chooses the decision label (``NO_COMM`` / ``ASK_B`` / ``ASK_C``) at every step,
while Agent A's concrete action text and B/C's replies are dispatched through ``Router``
(batched in lock-step across parallel episodes in ``VecCommEnv``).
"""
from __future__ import annotations

import random

from .backends import Request, Router
from .utils import ACTIONS, DEFAULT_MU, derive_seed


class CommEnv:
    def __init__(self, task, router: Router, lam: float = 0.05, mu: float = DEFAULT_MU, step_cost_shaping: bool = False):
        self.task, self.router, self.lam, self.mu = task, router, lam, mu
        self.step_cost_shaping = step_cost_shaping
        self.state = None
        self._seed = 0
        self._t = 0
        self._prev_c_comm = 0.0

    def _obs(self):
        o = self.task.observe(self.state, "A")
        msgs = self.task.decision_messages(o)
        return {
            "policy_messages": msgs,
            "policy_input": self.task.render_prompt(msgs),
            "allowed": self.task.allowed_actions(self.state),
            "obs": o,
        }

    def reset(self, scenario: dict, seed: int = 0) -> dict:
        self.state = self.task.initial_state(scenario)
        self._seed, self._t, self._prev_c_comm = seed, 0, 0.0
        return self._obs()

    def step(self, decision: str):
        assert decision in ACTIONS, decision
        task, st = self.task, self.state
        obs = task.observe(st, "A")
        r = self.router.batch([Request("A", "act", task.action_messages(obs, decision), derive_seed(self._seed, self._t, "act"),
                                       meta={"obs": obs, "decision": decision}, max_tokens=96)])[0]
        action = task.parse_action(r.text, decision)
        if action["type"] == "ask":
            to = action["to"]
            rr = self.router.batch([Request(to, "respond", task.responder_messages(st, to, action["content"]),
                                            derive_seed(self._seed, self._t, "respond"),
                                            meta={"obs": task.observe(st, to), "question": action["content"]}, max_tokens=160)])[0]
            action["reply"] = rr.text
        task.step(st, action)
        self._t += 1
        done = task.is_terminal(st)
        info = {"action": action}
        reward = 0.0
        if self.step_cost_shaping:
            cur_c = round(st.get("comm_tokens", 0) / 100.0, 4)
            delta_c = cur_c - self._prev_c_comm
            self._prev_c_comm = cur_c
            reward = -self.lam * delta_c - self.mu
            if done:
                ev = task.evaluate(st)
                reward += ev["R_task"]
                info.update(ev)
        elif done:
            ev = task.evaluate(st)
            reward = ev["R_task"] - self.lam * ev["C_comm"] - self.mu * ev["n_steps"]
            info.update(ev)
        return self._obs(), reward, done, info


class VecCommEnv:
    """Lock-step vectorized wrapper over N parallel scenario episodes (analogous to InterMimic's RLGPUEnv).

    Batches all Agent A ``act`` calls and all teammate ``respond`` calls across active environments
    into single concurrent ``Router.batch()`` invocations per step.
    """

    def __init__(self, task, router: Router, lam: float = 0.05, mu: float = DEFAULT_MU, step_cost_shaping: bool = False):
        self.task, self.router, self.lam, self.mu = task, router, lam, mu
        self.step_cost_shaping = step_cost_shaping
        self.states: list[dict] = []
        self.scenarios: list[dict] = []
        self.seeds: list[int] = []
        self.dones: list[bool] = []
        self._t: list[int] = []
        self._prev_c_comm: list[float] = []

    @property
    def num_envs(self) -> int:
        return len(self.states)

    def _obs_at(self, i: int) -> dict:
        st = self.states[i]
        o = self.task.observe(st, "A")
        msgs = self.task.decision_messages(o)
        return {
            "policy_messages": msgs,
            "policy_input": self.task.render_prompt(msgs),
            "allowed": self.task.allowed_actions(st),
            "obs": o,
            "scenario_id": self.scenarios[i]["scenario_id"],
            "scenario_type": self.scenarios[i].get("scenario_type", ""),
            "done": self.dones[i],
        }

    def reset(self, scenarios: list[dict], seeds: list[int] | int = 0) -> list[dict]:
        self.scenarios = list(scenarios)
        n = len(self.scenarios)
        if isinstance(seeds, int):
            self.seeds = [derive_seed(seeds, i, sc["scenario_id"]) for i, sc in enumerate(self.scenarios)]
        else:
            assert len(seeds) == n, "seeds length must match scenarios"
            self.seeds = list(seeds)
        self.states = [self.task.initial_state(sc) for sc in self.scenarios]
        self.dones = [self.task.is_terminal(st) for st in self.states]
        self._t = [0] * n
        self._prev_c_comm = [0.0] * n
        return [self._obs_at(i) for i in range(n)]

    def step(self, decisions: list[str | None]):
        assert len(decisions) == self.num_envs, "decisions length must match num_envs"
        active = [i for i, d in enumerate(self.dones) if not d]
        rewards = [0.0] * self.num_envs
        infos: list[dict] = [{} for _ in range(self.num_envs)]

        if active:
            act_reqs = []
            obs_cache = {}
            for i in active:
                dec = decisions[i]
                assert dec in ACTIONS, f"invalid decision {dec!r} at env {i}"
                obs_i = self.task.observe(self.states[i], "A")
                obs_cache[i] = obs_i
                act_reqs.append(
                    Request(
                        "A", "act", self.task.action_messages(obs_i, dec),
                        derive_seed(self.seeds[i], self._t[i], "act"),
                        meta={"obs": obs_i, "decision": dec}, max_tokens=96,
                    )
                )
            act_resps = self.router.batch(act_reqs)
            parsed_actions = {}
            ask_indices = []
            resp_reqs = []
            for i, resp in zip(active, act_resps):
                action = self.task.parse_action(resp.text, decisions[i])
                parsed_actions[i] = action
                if action["type"] == "ask":
                    to = action["to"]
                    ask_indices.append(i)
                    resp_reqs.append(
                        Request(
                            to, "respond", self.task.responder_messages(self.states[i], to, action["content"]),
                            derive_seed(self.seeds[i], self._t[i], "respond"),
                            meta={"obs": self.task.observe(self.states[i], to), "question": action["content"]},
                            max_tokens=160,
                        )
                    )
            if resp_reqs:
                resp_outs = self.router.batch(resp_reqs)
                for i, rr in zip(ask_indices, resp_outs):
                    parsed_actions[i]["reply"] = rr.text

            for i in active:
                st = self.states[i]
                action = parsed_actions[i]
                self.task.step(st, action)
                self._t[i] += 1
                done = self.task.is_terminal(st)
                self.dones[i] = done
                info = {"action": action, "decision": decisions[i]}
                rew = 0.0
                if self.step_cost_shaping:
                    cur_c = round(st.get("comm_tokens", 0) / 100.0, 4)
                    delta_c = cur_c - self._prev_c_comm[i]
                    self._prev_c_comm[i] = cur_c
                    rew = -self.lam * delta_c - self.mu
                    if done:
                        ev = self.task.evaluate(st)
                        rew += ev["R_task"]
                        info.update(ev)
                elif done:
                    ev = self.task.evaluate(st)
                    rew = ev["R_task"] - self.lam * ev["C_comm"] - self.mu * ev["n_steps"]
                    info.update(ev)
                rewards[i] = rew
                infos[i] = info

        obses = [self._obs_at(i) for i in range(self.num_envs)]
        return obses, rewards, list(self.dones), infos


def stratified_batches(rl_rows: list[dict], batch_size: int = 32, contrast_frac: tuple[float, float] = (0.3, 0.5),
                       seed: int = 0, drop_incomplete: bool = False):
    """Yield batches where 30-50% of states are contrastive (clear Q differences between actions).

    Rewards are untouched; use row["importance_weight"] (= 1/sample_prob) as the loss weight.
    """
    rows = [r for r in rl_rows if r["siblings_complete"] or not drop_incomplete]
    rng = random.Random(derive_seed(seed, "batches"))
    con = [r for r in rows if r["is_contrastive"]]
    flat = [r for r in rows if not r["is_contrastive"]]
    rng.shuffle(con)
    rng.shuffle(flat)
    lo, hi = contrast_frac
    while con or flat:
        target = rng.uniform(lo, hi)
        n_con = min(len(con), max(1, round(target * batch_size))) if con else 0
        n_flat = min(len(flat), batch_size - n_con)
        if n_flat < batch_size - n_con:  # flat pool exhausted: fill with contrastive
            n_con = min(len(con), batch_size - n_flat)
        batch = con[:n_con] + flat[:n_flat]
        con, flat = con[n_con:], flat[n_flat:]
        if not batch:
            break
        rng.shuffle(batch)
        yield batch
