# DataTree report

λ for headline numbers: 0.05   μ (step cost): 0.01

## Summary
```json
{
  "n_scenarios": 5,
  "scenario_types": {
    "C_key/missing": 2,
    "A_self": 1,
    "B_key/stale": 2
  },
  "n_decision_points": 16,
  "nodes_by_depth": {
    "0": 10,
    "1": 6
  },
  "nodes_by_scenario_type": {
    "C_key": 7,
    "A_self": 2,
    "B_key": 7
  },
  "siblings_complete_frac": 1.0,
  "n_rollouts": 252,
  "need_info_frac": 0.5625,
  "sample_prob_values": [
    0.25,
    0.85,
    1.0
  ],
  "behavior_policy_unforced": {
    "success": 0.8,
    "cost": 0.11,
    "asks_per_episode": 1.2
  },
  "api_stats": {
    "api_calls": 1622,
    "cache_hits": 0,
    "errors": 0,
    "by_role": {
      "A": 1260,
      "C": 165,
      "B": 149,
      "pruner": 48
    }
  }
}
```

## Headroom at λ=0.05 (IPW-weighted, complete decision points)

| policy | value | success | cost | n |
|---|---|---|---|---|
| oracle | 0.934 | 0.974 | 0.1163 | 16 |
| never_ask | 0.4567 | 0.4951 | 0.0603 | 16 |
| always_B | 0.9072 | 0.9584 | 0.1822 | 16 |
| always_C | 0.4794 | 0.5373 | 0.2251 | 16 |
| always_ask_best | 0.9265 | 0.974 | 0.1579 | 16 |

Headroom: oracle − never_ask = **+0.4773**, oracle − best fixed ask = **+0.0268**. If both are small, revise the task design before scaling up (spec §13.4).

## Label distribution vs λ (SFT, unbalanced)

| λ | NO_COMM | ASK_B | ASK_C | high-conf |
|---|---|---|---|---|
| 0.0 | 4 | 6 | 6 | 13 |
| 0.05 | 4 | 6 | 6 | 14 |
| 0.1 | 4 | 6 | 6 | 14 |
| 0.2 | 5 | 5 | 6 | 14 |
| 0.5 | 5 | 5 | 6 | 12 |
| 1.0 | 5 | 5 | 6 | 11 |
| 2.0 | 7 | 6 | 3 | 10 |

## λ sweep (success–cost)

| λ | policy | value | success | cost |
|---|---|---|---|---|
| 0.0 | oracle | 0.9398 | 0.974 | 0.1163 |
| 0.0 | never_ask | 0.4597 | 0.4951 | 0.0603 |
| 0.0 | always_B | 0.9163 | 0.9584 | 0.1822 |
| 0.0 | always_C | 0.4907 | 0.5373 | 0.2251 |
| 0.0 | always_ask_best | 0.9344 | 0.974 | 0.1579 |
| 0.05 | oracle | 0.934 | 0.974 | 0.1163 |
| 0.05 | never_ask | 0.4567 | 0.4951 | 0.0603 |
| 0.05 | always_B | 0.9072 | 0.9584 | 0.1822 |
| 0.05 | always_C | 0.4794 | 0.5373 | 0.2251 |
| 0.05 | always_ask_best | 0.9265 | 0.974 | 0.1579 |
| 0.1 | oracle | 0.9282 | 0.974 | 0.1163 |
| 0.1 | never_ask | 0.4537 | 0.4951 | 0.0603 |
| 0.1 | always_B | 0.8981 | 0.9584 | 0.1822 |
| 0.1 | always_C | 0.4682 | 0.5373 | 0.2251 |
| 0.1 | always_ask_best | 0.9186 | 0.974 | 0.1579 |
| 0.2 | oracle | 0.9167 | 0.974 | 0.1137 |
| 0.2 | never_ask | 0.4476 | 0.4951 | 0.0603 |
| 0.2 | always_B | 0.8799 | 0.9584 | 0.1822 |
| 0.2 | always_C | 0.4457 | 0.5373 | 0.2251 |
| 0.2 | always_ask_best | 0.9028 | 0.974 | 0.1579 |
| 0.5 | oracle | 0.8826 | 0.974 | 0.1137 |
| 0.5 | never_ask | 0.4295 | 0.4951 | 0.0603 |
| 0.5 | always_B | 0.8253 | 0.9584 | 0.1822 |
| 0.5 | always_C | 0.3781 | 0.5373 | 0.2251 |
| 0.5 | always_ask_best | 0.8555 | 0.974 | 0.1579 |
| 1.0 | oracle | 0.8257 | 0.974 | 0.1137 |
| 1.0 | never_ask | 0.3994 | 0.4951 | 0.0603 |
| 1.0 | always_B | 0.7342 | 0.9584 | 0.1822 |
| 1.0 | always_C | 0.2656 | 0.5373 | 0.2251 |
| 1.0 | always_ask_best | 0.7765 | 0.974 | 0.1579 |
| 2.0 | oracle | 0.7122 | 0.9636 | 0.108 |
| 2.0 | never_ask | 0.339 | 0.4951 | 0.0603 |
| 2.0 | always_B | 0.552 | 0.9584 | 0.1822 |
| 2.0 | always_C | 0.0405 | 0.5373 | 0.2251 |
| 2.0 | always_ask_best | 0.6186 | 0.9636 | 0.1526 |

## Leakage check

nodes checked: 16, leaks: **0**, teammate-reply warnings (unsupported values, i.e. hallucination): 0
