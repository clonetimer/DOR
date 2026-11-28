# R1-CHG007 unequal-cost supplementary replay receipt

Status: EXPLORATORY_EXECUTED / focused Windows and Linux contract tests PASS. DOR optimizer/protocol commit ec8d4e0406e001a9d1696e02e05ad3e989b01f69, run https://github.com/clonetimer/DOR/actions/runs/46126378772. Original module commit cc889a7447efc5e3aa22a161bb4e345f7f1163c3, run 46126258353; autogen migration dc6085a4f8b8ba65fc9fdcbd3ac225bc38656aa4, run https://github.com/clonetimer/autogen/actions/runs/46126265676. Both migrations preserve original pilot Git blobs. No default branch or release interface changes.

## Reproduction and scope
All 1,116 source files hash-verified; existing simulated cohort 540 scenarios, TRAIN270/CAL135/DEV VAL135, 6/3/3 separate parameter profiles. No new cohort, no protected TEST. The five previously selected models refit without re-ranking, original CAL temperatures and 675/675 calibrated risk predictions exactly reproduced. Two initial views, three hypothetical cost ratios (hydraulic:actuator 1:1,1:2,2:1), six budget caps (0/17/34/68/135/270 units), ten policy/seed combinations: 360 curves, 48,600 decisions. All 48,600 case choices obey original prediction columns and budget; independent audit 10,080 metric checks matched. One action maximum per case, .1 assumed loss/unit, classification costs unchanged 5/1/2. No live acquisition, actual measured price, or new blind test.

## Realized total loss at budget 68
View / H:A / fixed hydraulic / fixed actuator / greedy positive net / exact positive net / coarse conditional MI proxy:
- Raw 1:1: 43.8 / 52.8 / 39.8 / 39.8 / 74.8
- Raw 1:2: 43.8 / 64.8 / 39.8 / 39.8 / 72.8
- Raw 2:1: 56.8 / 52.8 / 50.5 / 45.8 / 74.8
- Physics 1:1: 48.8 / 55.8 / 36.8 / 36.8 / 55.8
- Physics 1:2: 48.8 / 62.8 / 36.8 / 36.8 / 55.8
- Physics 2:1: 58.8 / 55.8 / 52.8 / 51.8 / 59.8

Exact/greedy actual spending at raw 2:1 cap68: 68/65 units. Thus equal cap not identical actual spend. Exact total loss versus each comparator across 30 nonzero-cap/view/cost settings (better/tie/worse): fixed hydraulic20/4/6, fixed actuator27/0/3, cheapest low-confidence18/4/8, greedy6/24/0, entropy17/11/2, discrete conditional MI proxy26/4/0. Against 90 seeded random settings88/2/0. These are correlated repeated settings, not independent trials or significance tests. Exact allocation maximizes estimated net gain, not actual future diagnostic performance. Even exact allocation is not uniformly better than simple engineering policies. Discrete MI uses small CAL cells (minimum one case) and half-count smoothing; not a continuous MI estimator. No tuning on these already-viewed outcomes. E7 remains BLOCKED_EXTERNAL_EVIDENCE.

Evidence delivered separately (no raw/private observations uploaded here): results.json SHA-256 a35f6b23e29af74dba2267a42fd8dbf02664bd60602d5dcd13ac7922536b566b; decisions.csv SHA-256 111cb46442d168a9cb039bfb770fcab7884430e1786a8c069ac62e7ac11666e5; evaluator SHA-256 b9adcb18df75ad8377944ea8ab4b052e17af5663a3cebee8b294690a6da11c60. Full research bundle contains evaluator, frozen predictions and independent audit. No claim that all historical data/experiments are part of the public DOR repo.
