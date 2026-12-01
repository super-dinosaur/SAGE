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
  "n_decision_points": 289,
  "nodes_by_depth": {
    "0": 140,
    "1": 149
  },
  "nodes_by_scenario_type": {
    "B_key": 105,
    "C_key": 100,
    "A_self": 84
  },
  "siblings_complete_frac": 1.0,
  "n_rollouts": 4221,
  "need_info_frac": 0.8789,
  "sample_prob_values": [
    0.25,
    0.85,
    1.0
  ],
  "behavior_policy_unforced": {
    "success": 0.8875,
    "cost": 0.2659,
    "asks_per_episode": 2.4125
  },
  "api_stats": {
    "api_calls": 33300,
    "cache_hits": 0,
    "errors": 0,
    "by_role": {
      "A": 24179,
      "B": 5735,
      "C": 2519,
      "pruner": 867
    }
  }
}
```

## Headroom at λ=0.05 (IPW-weighted, complete decision points)

| policy | value | success | cost | n |
|---|---|---|---|---|
| oracle | 0.9192 | 0.9633 | 0.2019 | 289 |
| never_ask | 0.7161 | 0.7599 | 0.1778 | 289 |
| always_B | 0.8135 | 0.8729 | 0.3342 | 289 |
| always_C | 0.8346 | 0.8965 | 0.3529 | 289 |
| always_ask_best | 0.8875 | 0.9418 | 0.292 | 289 |

Headroom: oracle − never_ask = **+0.2031**, oracle − best fixed ask = **+0.0846**. If both are small, revise the task design before scaling up (spec §13.4).

## Label distribution vs λ (SFT, unbalanced)

| λ | NO_COMM | ASK_B | ASK_C | high-conf |
|---|---|---|---|---|
| 0.0 | 143 | 79 | 67 | 164 |
| 0.05 | 152 | 73 | 64 | 184 |
| 0.1 | 156 | 69 | 64 | 186 |
| 0.2 | 159 | 66 | 64 | 186 |
| 0.5 | 165 | 60 | 64 | 185 |
| 1.0 | 168 | 58 | 63 | 187 |
| 2.0 | 177 | 51 | 61 | 197 |

## λ sweep (success–cost)

| λ | policy | value | success | cost |
|---|---|---|---|---|
| 0.0 | oracle | 0.9294 | 0.9633 | 0.2067 |
| 0.0 | never_ask | 0.725 | 0.7599 | 0.1778 |
| 0.0 | always_B | 0.8302 | 0.8729 | 0.3342 |
| 0.0 | always_C | 0.8522 | 0.8965 | 0.3529 |
| 0.0 | always_ask_best | 0.9021 | 0.9418 | 0.2948 |
| 0.05 | oracle | 0.9192 | 0.9633 | 0.2019 |
| 0.05 | never_ask | 0.7161 | 0.7599 | 0.1778 |
| 0.05 | always_B | 0.8135 | 0.8729 | 0.3342 |
| 0.05 | always_C | 0.8346 | 0.8965 | 0.3529 |
| 0.05 | always_ask_best | 0.8875 | 0.9418 | 0.292 |
| 0.1 | oracle | 0.9092 | 0.9633 | 0.2012 |
| 0.1 | never_ask | 0.7073 | 0.7599 | 0.1778 |
| 0.1 | always_B | 0.7968 | 0.8729 | 0.3342 |
| 0.1 | always_C | 0.8169 | 0.8965 | 0.3529 |
| 0.1 | always_ask_best | 0.873 | 0.9418 | 0.2906 |
| 0.2 | oracle | 0.8891 | 0.9633 | 0.2008 |
| 0.2 | never_ask | 0.6895 | 0.7599 | 0.1778 |
| 0.2 | always_B | 0.7634 | 0.8729 | 0.3342 |
| 0.2 | always_C | 0.7817 | 0.8965 | 0.3529 |
| 0.2 | always_ask_best | 0.8439 | 0.9418 | 0.2905 |
| 0.5 | oracle | 0.8289 | 0.9633 | 0.2004 |
| 0.5 | never_ask | 0.6361 | 0.7599 | 0.1778 |
| 0.5 | always_B | 0.6631 | 0.8729 | 0.3342 |
| 0.5 | always_C | 0.6758 | 0.8965 | 0.3529 |
| 0.5 | always_ask_best | 0.7568 | 0.9418 | 0.2904 |
| 1.0 | oracle | 0.7293 | 0.9584 | 0.1951 |
| 1.0 | never_ask | 0.5472 | 0.7599 | 0.1778 |
| 1.0 | always_B | 0.4961 | 0.8729 | 0.3342 |
| 1.0 | always_C | 0.4994 | 0.8965 | 0.3529 |
| 1.0 | always_ask_best | 0.6124 | 0.9398 | 0.2877 |
| 2.0 | oracle | 0.5384 | 0.9477 | 0.1878 |
| 2.0 | never_ask | 0.3694 | 0.7599 | 0.1778 |
| 2.0 | always_B | 0.1619 | 0.8729 | 0.3342 |
| 2.0 | always_C | 0.1465 | 0.8965 | 0.3529 |
| 2.0 | always_ask_best | 0.3252 | 0.9384 | 0.2868 |

## Leakage check

nodes checked: 289, leaks: **0**, teammate-reply warnings (unsupported values, i.e. hallucination): 0
