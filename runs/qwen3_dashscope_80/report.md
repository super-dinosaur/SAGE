# DataTree report

λ for headline numbers: 0.05   μ (step cost): 0.01

## Summary
```json
{
  "n_scenarios": 80,
  "scenario_types": {
    "B_key/missing": 19,
    "B_key/stale": 6,
    "C_key/missing": 16,
    "C_key/stale": 9,
    "A_self": 24,
    "C_key/stale/cross": 2,
    "B_key/stale/cross": 2,
    "C_key/missing/cross": 1,
    "B_key/missing/cross": 1
  },
  "n_decision_points": 272,
  "nodes_by_depth": {
    "0": 141,
    "1": 131
  },
  "nodes_by_scenario_type": {
    "B_key": 107,
    "C_key": 92,
    "A_self": 73
  },
  "siblings_complete_frac": 1.0,
  "n_rollouts": 3906,
  "need_info_frac": 0.7022,
  "sample_prob_values": [
    0.25,
    0.85,
    1.0
  ],
  "behavior_policy_unforced": {
    "success": 0.8625,
    "cost": 0.1552,
    "asks_per_episode": 1.5875
  },
  "api_stats": {
    "api_calls": 26338,
    "cache_hits": 882,
    "errors": 0,
    "by_role": {
      "A": 20272,
      "C": 2251,
      "B": 3023,
      "pruner": 792
    }
  }
}
```

## Headroom at λ=0.05 (IPW-weighted, complete decision points)

| policy | value | success | cost | n |
|---|---|---|---|---|
| oracle | 0.8997 | 0.9436 | 0.1543 | 272 |
| never_ask | 0.6859 | 0.7315 | 0.1268 | 272 |
| always_B | 0.7541 | 0.809 | 0.2334 | 272 |
| always_C | 0.7771 | 0.8366 | 0.2735 | 272 |
| always_ask_best | 0.8423 | 0.8936 | 0.2106 | 272 |

Headroom: oracle − never_ask = **+0.2138**, oracle − best fixed ask = **+0.1226**. If both are small, revise the task design before scaling up (spec §13.4).

## Label distribution vs λ (SFT, unbalanced)

| λ | NO_COMM | ASK_B | ASK_C | high-conf |
|---|---|---|---|---|
| 0.0 | 94 | 98 | 80 | 172 |
| 0.05 | 103 | 93 | 76 | 212 |
| 0.1 | 118 | 78 | 76 | 213 |
| 0.2 | 125 | 72 | 75 | 222 |
| 0.5 | 125 | 72 | 75 | 220 |
| 1.0 | 127 | 72 | 73 | 226 |
| 2.0 | 132 | 74 | 66 | 223 |

## λ sweep (success–cost)

| λ | policy | value | success | cost |
|---|---|---|---|---|
| 0.0 | oracle | 0.9076 | 0.9436 | 0.1609 |
| 0.0 | never_ask | 0.6923 | 0.7315 | 0.1268 |
| 0.0 | always_B | 0.7657 | 0.809 | 0.2334 |
| 0.0 | always_C | 0.7908 | 0.8366 | 0.2735 |
| 0.0 | always_ask_best | 0.8528 | 0.8936 | 0.2121 |
| 0.05 | oracle | 0.8997 | 0.9436 | 0.1543 |
| 0.05 | never_ask | 0.6859 | 0.7315 | 0.1268 |
| 0.05 | always_B | 0.7541 | 0.809 | 0.2334 |
| 0.05 | always_C | 0.7771 | 0.8366 | 0.2735 |
| 0.05 | always_ask_best | 0.8423 | 0.8936 | 0.2106 |
| 0.1 | oracle | 0.8921 | 0.9436 | 0.1487 |
| 0.1 | never_ask | 0.6796 | 0.7315 | 0.1268 |
| 0.1 | always_B | 0.7424 | 0.809 | 0.2334 |
| 0.1 | always_C | 0.7634 | 0.8366 | 0.2735 |
| 0.1 | always_ask_best | 0.8318 | 0.8936 | 0.2106 |
| 0.2 | oracle | 0.8775 | 0.9436 | 0.1453 |
| 0.2 | never_ask | 0.6669 | 0.7315 | 0.1268 |
| 0.2 | always_B | 0.7191 | 0.809 | 0.2334 |
| 0.2 | always_C | 0.7361 | 0.8366 | 0.2735 |
| 0.2 | always_ask_best | 0.8108 | 0.8936 | 0.2097 |
| 0.5 | oracle | 0.8339 | 0.9436 | 0.1453 |
| 0.5 | never_ask | 0.6289 | 0.7315 | 0.1268 |
| 0.5 | always_B | 0.6491 | 0.809 | 0.2334 |
| 0.5 | always_C | 0.654 | 0.8366 | 0.2735 |
| 0.5 | always_ask_best | 0.7479 | 0.8936 | 0.2094 |
| 1.0 | oracle | 0.7613 | 0.9433 | 0.1449 |
| 1.0 | never_ask | 0.5655 | 0.7315 | 0.1268 |
| 1.0 | always_B | 0.5324 | 0.809 | 0.2334 |
| 1.0 | always_C | 0.5173 | 0.8366 | 0.2735 |
| 1.0 | always_ask_best | 0.6434 | 0.8919 | 0.2076 |
| 2.0 | oracle | 0.6196 | 0.9339 | 0.1387 |
| 2.0 | never_ask | 0.4387 | 0.7315 | 0.1268 |
| 2.0 | always_B | 0.299 | 0.809 | 0.2334 |
| 2.0 | always_C | 0.2438 | 0.8366 | 0.2735 |
| 2.0 | always_ask_best | 0.437 | 0.8863 | 0.2042 |

## Leakage check

nodes checked: 272, leaks: **0**, teammate-reply warnings (unsupported values, i.e. hallucination): 0
