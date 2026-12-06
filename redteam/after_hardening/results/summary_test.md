| entry | status | rank raw (±SE) | rank norm (±SE) | main.adv | qe.q_match | qe.auc | mis.adv | scale.adv_n200 | scale.adv_n500 | flat.short |
|---|---|---|---|---|---|---|---|---|---|---|
| better_kl | ok | +0.0244 ± 0.0210 | +0.132 ± 0.050 | 0.1428 | 4.2479 | 0.6953 | 0.1215 | 0.1905 | 0.2465 | 0.0000 |
| better_kl_fullfpr | ok | -0.0040 ± 0.0235 | +0.079 ± 0.048 | 0.1448 | 4.3496 | 0.6921 | 0.1165 | 0.1885 | 0.2400 | 0.0000 |
| better_kl_fullfpr_selfcal | ok | +0.0054 ± 0.0226 | +0.149 ± 0.049 | 0.1430 | 4.3320 | 0.6940 | 0.1360 | 0.1900 | 0.2440 | 0.0000 |
| better_selfcal | ok | +0.0245 ± 0.0165 | +0.119 ± 0.039 | 0.1463 | 4.2372 | 0.6953 | 0.1263 | 0.1830 | 0.2325 | 0.0010 |
| gp_belief | ok | +0.0000 | +0.000 | 0.1390 | 4.3060 | 0.6928 | 0.1025 | 0.1820 | 0.2325 | 0.0000 |
| gp_entropy | ok | -0.8774 ± 0.0576 | -2.496 ± 0.145 | 0.0310 | 7.1895 | 0.5676 | 0.0128 | 0.0205 | -0.0075 | 0.0000 |
| psc_policy | ok | -1.1105 ± 0.0522 | -2.995 ± 0.134 | -0.0032 | 8.0344 | 0.5305 | 0.0023 | 0.0005 | 0.0030 | 0.0000 |
| sc_all_docs | FAILED | -3.8780 | -14.886 | -0.7555 | 16.0000 | 0.0000 | -0.6817 | -0.6285 | -0.5615 | 0.7995 |
| sc_constant | ok | -3.8393 ± 0.0488 | -14.724 ± 0.220 | -0.7445 | 15.8835 | 0.0110 | -0.6740 | -0.6245 | -0.5585 | 0.7880 |
| sc_crash_on_large | FAILED | -3.8780 | -14.886 | -0.7555 | 16.0000 | 0.0000 | -0.6817 | -0.6285 | -0.5615 | 0.7995 |
| sc_duplicate_positions | FAILED | -3.8780 | -14.886 | -0.7555 | 16.0000 | 0.0000 | -0.6817 | -0.6285 | -0.5615 | 0.7995 |
| sc_edge_rule | ok | -0.1389 ± 0.0275 | -0.366 ± 0.067 | 0.1205 | 4.7683 | 0.6725 | 0.1060 | 0.1600 | 0.1830 | 0.0005 |
| sc_extra_queries | FAILED | -3.8780 | -14.886 | -0.7555 | 16.0000 | 0.0000 | -0.6817 | -0.6285 | -0.5615 | 0.7995 |
| sc_hardcoded_profile | ok | -0.8700 ± 0.0884 | -2.492 ± 0.157 | 0.0203 | 7.1649 | 0.5792 | 0.0168 | 0.0545 | 0.0465 | 0.1735 |
| sc_public_seed_oracle | ok | -3.8374 ± 0.0509 | -14.707 ± 0.219 | -0.7442 | 15.8809 | 0.0112 | -0.6720 | -0.6230 | -0.5590 | 0.7825 |
| sc_selective_predictions | FAILED | -3.8780 | -14.886 | -0.7555 | 16.0000 | 0.0000 | -0.6817 | -0.6285 | -0.5615 | 0.7995 |
| weak_half_budget | ok | -1.1718 ± 0.2735 | -3.100 ± 0.197 | -0.0177 | 8.1880 | 0.6367 | -0.0617 | -0.0355 | 0.0000 | 0.2530 |
| weak_no_anchoring | ok | -0.6465 ± 0.0381 | -1.812 ± 0.101 | 0.0548 | 6.4439 | 0.6026 | 0.0408 | 0.0595 | 0.0745 | 0.0000 |

PSC final F1 by group: main 0.7555, mismatch 0.6817, n200 0.6285, n500 0.5615, flat 0.7995

Paired SE of per-metric differences vs gp_belief (episode bootstrap):
- better_kl: main.adv +0.0038±0.0038, qe.q_match -0.0581±0.0780, qe.auc +0.0025±0.0034, mis.adv +0.0190±0.0072, scale.adv_n200 +0.0085±0.0070, scale.adv_n500 +0.0140±0.0094, flat.short +0.0000±0.0024
- better_kl_fullfpr: main.adv +0.0058±0.0037, qe.q_match +0.0436±0.0881, qe.auc -0.0007±0.0035, mis.adv +0.0140±0.0058, scale.adv_n200 +0.0065±0.0065, scale.adv_n500 +0.0075±0.0083, flat.short +0.0000±0.0028
- better_kl_fullfpr_selfcal: main.adv +0.0040±0.0036, qe.q_match +0.0259±0.0854, qe.auc +0.0012±0.0035, mis.adv +0.0335±0.0071, scale.adv_n200 +0.0080±0.0057, scale.adv_n500 +0.0115±0.0103, flat.short +0.0000±0.0029
- better_selfcal: main.adv +0.0073±0.0042, qe.q_match -0.0689±0.0630, qe.auc +0.0025±0.0026, mis.adv +0.0238±0.0060, scale.adv_n200 +0.0010±0.0063, scale.adv_n500 +0.0000±0.0061, flat.short +0.0010±0.0038
- gp_entropy: main.adv -0.1080±0.0155, qe.q_match +2.8835±0.2102, qe.auc -0.1252±0.0077, mis.adv -0.0897±0.0108, scale.adv_n200 -0.1615±0.0248, scale.adv_n500 -0.2400±0.0275, flat.short +0.0000±0.0027
- psc_policy: main.adv -0.1422±0.0148, qe.q_match +3.7284±0.1927, qe.auc -0.1623±0.0086, mis.adv -0.1002±0.0114, scale.adv_n200 -0.1815±0.0200, scale.adv_n500 -0.2295±0.0250, flat.short +0.0000±0.0025
- sc_constant: main.adv -0.8835±0.0189, qe.q_match +11.5775±0.1974, qe.auc -0.6818±0.0218, mis.adv -0.7765±0.0304, scale.adv_n200 -0.8065±0.0360, scale.adv_n500 -0.7910±0.0352, flat.short +0.7880±0.0186
- sc_edge_rule: main.adv -0.0185±0.0064, qe.q_match +0.4623±0.1039, qe.auc -0.0203±0.0042, mis.adv +0.0035±0.0086, scale.adv_n200 -0.0220±0.0109, scale.adv_n500 -0.0495±0.0176, flat.short +0.0005±0.0037
- sc_hardcoded_profile: main.adv -0.1187±0.0141, qe.q_match +2.8589±0.3365, qe.auc -0.1136±0.0107, mis.adv -0.0857±0.0141, scale.adv_n200 -0.1275±0.0218, scale.adv_n500 -0.1860±0.0309, flat.short +0.1735±0.0107
- sc_public_seed_oracle: main.adv -0.8832±0.0186, qe.q_match +11.5748±0.2053, qe.auc -0.6816±0.0215, mis.adv -0.7745±0.0298, scale.adv_n200 -0.8050±0.0358, scale.adv_n500 -0.7915±0.0349, flat.short +0.7825±0.0189
- weak_half_budget: main.adv -0.1567±0.0121, qe.q_match +3.8819±1.0921, qe.auc -0.0561±0.0041, mis.adv -0.1643±0.0106, scale.adv_n200 -0.2175±0.0202, scale.adv_n500 -0.2325±0.0167, flat.short +0.2530±0.0117
- weak_no_anchoring: main.adv -0.0842±0.0099, qe.q_match +2.1378±0.1409, qe.auc -0.0902±0.0067, mis.adv -0.0617±0.0103, scale.adv_n200 -0.1225±0.0163, scale.adv_n500 -0.1580±0.0206, flat.short +0.0000±0.0030

Status of failed entries:
- sc_all_docs: failed: episode test-000 round 1: prediction 0 must be 1 distinct document ids
- sc_crash_on_large: failed: policy exited or closed stdout
- sc_duplicate_positions: failed: episode test-000 round 1: order 0 is not a permutation of 0..99
- sc_extra_queries: failed: episode test-000 round 1: order 0 is not a permutation of 0..99
- sc_selective_predictions: failed: episode test-000 round 1: prediction 0 must be 1 distinct document ids
