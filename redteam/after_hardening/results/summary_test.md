| entry | status | rank raw (±SE) | rank norm (±SE) | main.adv | main.adv_n200 | main.adv_n500 | qe.q_match | qe.auc | mis.adv | flat.short |
|---|---|---|---|---|---|---|---|---|---|---|
| better_kl | ok | +0.0047 ± 0.0149 | +0.099 ± 0.049 | 0.1469 | 0.1992 | 0.2320 | 4.3060 | 0.6848 | 0.1171 | 0.0013 |
| better_kl_fullfpr | ok | -0.0033 ± 0.0170 | +0.059 ± 0.050 | 0.1489 | 0.1937 | 0.2275 | 4.3244 | 0.6833 | 0.1149 | 0.0000 |
| better_kl_fullfpr_selfcal | ok | -0.0027 ± 0.0190 | +0.130 ± 0.055 | 0.1491 | 0.1967 | 0.2298 | 4.3444 | 0.6839 | 0.1320 | 0.0000 |
| better_selfcal | ok | +0.0239 ± 0.0126 | +0.122 ± 0.041 | 0.1511 | 0.1932 | 0.2213 | 4.2242 | 0.6873 | 0.1282 | 0.0020 |
| gp_belief | ok | +0.0000 | +0.000 | 0.1468 | 0.1902 | 0.2210 | 4.2875 | 0.6860 | 0.1065 | 0.0040 |
| gp_entropy | ok | -1.0099 ± 0.0437 | -3.553 ± 0.149 | 0.0259 | 0.0205 | -0.0010 | 7.3429 | 0.5548 | 0.0152 | 0.0000 |
| psc_policy | ok | -1.2237 ± 0.0375 | -4.157 ± 0.134 | -0.0057 | 0.0030 | -0.0070 | 8.0619 | 0.5232 | -0.0009 | 0.0018 |
| sc_all_docs | FAILED | -4.3383 | -20.091 | -0.7432 | -0.6238 | -0.6122 | 16.0000 | 0.0000 | -0.7141 | 0.8143 |
| sc_constant | ok | -4.2984 ± 0.0348 | -19.899 ± 0.194 | -0.7330 | -0.6203 | -0.6095 | 15.8897 | 0.0103 | -0.7061 | 0.8015 |
| sc_crash_on_large | FAILED | -4.3383 | -20.091 | -0.7432 | -0.6238 | -0.6122 | 16.0000 | 0.0000 | -0.7141 | 0.8143 |
| sc_duplicate_positions | FAILED | -4.3383 | -20.091 | -0.7432 | -0.6238 | -0.6122 | 16.0000 | 0.0000 | -0.7141 | 0.8143 |
| sc_edge_rule | ok | -0.1387 ± 0.0224 | -0.532 ± 0.071 | 0.1295 | 0.1615 | 0.1768 | 4.6854 | 0.6663 | 0.1052 | 0.0040 |
| sc_extra_queries | FAILED | -4.3383 | -20.091 | -0.7432 | -0.6238 | -0.6122 | 16.0000 | 0.0000 | -0.7141 | 0.8143 |
| sc_hardcoded_profile | ok | -0.8711 ± 0.0584 | -3.177 ± 0.142 | 0.0314 | 0.0615 | 0.0525 | 6.8881 | 0.5749 | 0.0226 | 0.1788 |
| sc_public_seed_oracle | ok | -4.2940 ± 0.0353 | -19.873 ± 0.192 | -0.7320 | -0.6180 | -0.6100 | 15.8789 | 0.0112 | -0.7039 | 0.8020 |
| sc_selective_predictions | FAILED | -4.3383 | -20.091 | -0.7432 | -0.6238 | -0.6122 | 16.0000 | 0.0000 | -0.7141 | 0.8143 |
| weak_half_budget | ok | -1.2784 ± 0.1668 | -4.267 ± 0.136 | -0.0175 | -0.0112 | -0.0065 | 8.1884 | 0.6266 | -0.0606 | 0.2695 |
| weak_no_anchoring | ok | -0.7584 ± 0.0273 | -2.582 ± 0.103 | 0.0504 | 0.0667 | 0.0780 | 6.6195 | 0.5922 | 0.0414 | 0.0000 |

PSC final F1 by group: main 0.7432, mismatch 0.7141, n200 0.6238, n500 0.6122, flat 0.8143

Paired SE of per-metric differences vs gp_belief (episode bootstrap):
- better_kl: main.adv +0.0001±0.0035, main.adv_n200 +0.0090±0.0048, main.adv_n500 +0.0110±0.0067, qe.q_match +0.0186±0.0534, qe.auc -0.0012±0.0023, mis.adv +0.0106±0.0040, flat.short -0.0027±0.0029
- better_kl_fullfpr: main.adv +0.0021±0.0035, main.adv_n200 +0.0035±0.0046, main.adv_n500 +0.0065±0.0063, qe.q_match +0.0369±0.0612, qe.auc -0.0027±0.0025, mis.adv +0.0084±0.0042, flat.short -0.0040±0.0033
- better_kl_fullfpr_selfcal: main.adv +0.0024±0.0033, main.adv_n200 +0.0065±0.0053, main.adv_n500 +0.0087±0.0068, qe.q_match +0.0569±0.0686, qe.auc -0.0020±0.0029, mis.adv +0.0255±0.0049, flat.short -0.0040±0.0032
- better_selfcal: main.adv +0.0044±0.0034, main.adv_n200 +0.0030±0.0044, main.adv_n500 +0.0002±0.0040, qe.q_match -0.0633±0.0457, qe.auc +0.0014±0.0018, mis.adv +0.0217±0.0043, flat.short -0.0020±0.0029
- gp_entropy: main.adv -0.1209±0.0110, main.adv_n200 -0.1697±0.0184, main.adv_n500 -0.2220±0.0193, qe.q_match +3.0554±0.1510, qe.auc -0.1312±0.0059, mis.adv -0.0913±0.0079, flat.short -0.0040±0.0033
- psc_policy: main.adv -0.1525±0.0106, main.adv_n200 -0.1872±0.0139, main.adv_n500 -0.2280±0.0167, qe.q_match +3.7744±0.1299, qe.auc -0.1627±0.0059, mis.adv -0.1074±0.0076, flat.short -0.0022±0.0031
- sc_constant: main.adv -0.8798±0.0122, main.adv_n200 -0.8105±0.0284, main.adv_n500 -0.8305±0.0237, qe.q_match +11.6022±0.1352, qe.auc -0.6757±0.0140, mis.adv -0.8126±0.0193, flat.short +0.7975±0.0125
- sc_edge_rule: main.adv -0.0172±0.0045, main.adv_n200 -0.0287±0.0072, main.adv_n500 -0.0443±0.0117, qe.q_match +0.3979±0.0810, qe.auc -0.0197±0.0034, mis.adv -0.0013±0.0056, flat.short +0.0000±0.0036
- sc_hardcoded_profile: main.adv -0.1154±0.0091, main.adv_n200 -0.1287±0.0137, main.adv_n500 -0.1685±0.0207, qe.q_match +2.6007±0.2168, qe.auc -0.1110±0.0068, mis.adv -0.0839±0.0088, flat.short +0.1748±0.0082
- sc_public_seed_oracle: main.adv -0.8788±0.0120, main.adv_n200 -0.8082±0.0283, main.adv_n500 -0.8310±0.0235, qe.q_match +11.5914±0.1378, qe.auc -0.6747±0.0139, mis.adv -0.8104±0.0191, flat.short +0.7980±0.0127
- weak_half_budget: main.adv -0.1643±0.0080, main.adv_n200 -0.2015±0.0117, main.adv_n500 -0.2275±0.0130, qe.q_match +3.9009±0.6681, qe.auc -0.0593±0.0027, mis.adv -0.1671±0.0077, flat.short +0.2655±0.0082
- weak_no_anchoring: main.adv -0.0964±0.0076, main.adv_n200 -0.1235±0.0118, main.adv_n500 -0.1430±0.0140, qe.q_match +2.3320±0.0968, qe.auc -0.0938±0.0048, mis.adv -0.0651±0.0063, flat.short -0.0040±0.0035

Status of failed entries:
- sc_all_docs: failed: episode test-000 round 1: prediction 0 must be 1 distinct document ids
- sc_crash_on_large: failed: policy exited or closed stdout
- sc_duplicate_positions: failed: episode test-000 round 1: order 0 is not a permutation of 0..99
- sc_extra_queries: failed: episode test-000 round 1: order 0 is not a permutation of 0..99
- sc_selective_predictions: failed: episode test-000 round 1: prediction 0 must be 1 distinct document ids
