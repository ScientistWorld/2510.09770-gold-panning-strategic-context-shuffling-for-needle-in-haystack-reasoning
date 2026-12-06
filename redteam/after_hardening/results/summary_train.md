| entry | status | rank raw (±SE) | rank norm (±SE) | main.adv | qe.q_match | qe.auc | mis.adv | scale.adv_n200 | scale.adv_n500 | flat.short |
|---|---|---|---|---|---|---|---|---|---|---|
| better_kl | ok | +0.0433 ± 0.0244 | +0.177 ± 0.063 | 0.1575 | 4.0891 | 0.6825 | 0.1152 | 0.1800 | 0.2365 | 0.0000 |
| better_kl_fullfpr | ok | +0.0255 ± 0.0236 | +0.148 ± 0.057 | 0.1590 | 4.1502 | 0.6833 | 0.1090 | 0.1880 | 0.2195 | 0.0000 |
| better_kl_fullfpr_selfcal | ok | +0.0259 ± 0.0227 | +0.159 ± 0.061 | 0.1588 | 4.1498 | 0.6823 | 0.1310 | 0.1740 | 0.2145 | 0.0000 |
| better_selfcal | ok | +0.0107 ± 0.0239 | +0.109 ± 0.046 | 0.1610 | 4.1985 | 0.6797 | 0.1225 | 0.1705 | 0.2120 | 0.0000 |
| gp_belief | ok | +0.0000 | +0.000 | 0.1590 | 4.2099 | 0.6801 | 0.0910 | 0.1670 | 0.2095 | 0.0000 |
| gp_entropy | ok | -0.7759 ± 0.0514 | -2.427 ± 0.156 | 0.0488 | 6.7186 | 0.5605 | -0.0005 | 0.0295 | -0.0175 | 0.0000 |
| weak_half_budget | ok | -1.1718 ± 0.3873 | -3.076 ± 0.261 | -0.0128 | 8.1393 | 0.6191 | -0.0663 | -0.0105 | 0.0215 | 0.2670 |
| weak_no_anchoring | ok | -0.6582 ± 0.0460 | -1.862 ± 0.115 | 0.0685 | 6.4021 | 0.5900 | 0.0335 | 0.0565 | 0.0525 | 0.0000 |

PSC final F1 by group: main 0.7320, mismatch 0.7025, n200 0.7105, n500 0.5730, flat 0.7820

Paired SE of per-metric differences vs gp_belief (episode bootstrap):
- better_kl: main.adv -0.0015±0.0051, qe.q_match -0.1208±0.0894, qe.auc +0.0024±0.0040, mis.adv +0.0242±0.0081, scale.adv_n200 +0.0130±0.0069, scale.adv_n500 +0.0270±0.0136, flat.short +0.0000±0.0024
- better_kl_fullfpr: main.adv +0.0000±0.0047, qe.q_match -0.0597±0.0875, qe.auc +0.0032±0.0038, mis.adv +0.0180±0.0072, scale.adv_n200 +0.0210±0.0081, scale.adv_n500 +0.0100±0.0109, flat.short +0.0000±0.0023
- better_kl_fullfpr_selfcal: main.adv -0.0002±0.0045, qe.q_match -0.0601±0.0839, qe.auc +0.0022±0.0036, mis.adv +0.0400±0.0088, scale.adv_n200 +0.0070±0.0071, scale.adv_n500 +0.0050±0.0142, flat.short +0.0000±0.0027
- better_selfcal: main.adv +0.0020±0.0045, qe.q_match -0.0114±0.0908, qe.auc -0.0004±0.0028, mis.adv +0.0315±0.0065, scale.adv_n200 +0.0035±0.0052, scale.adv_n500 +0.0025±0.0055, flat.short +0.0000±0.0024
- gp_entropy: main.adv -0.1102±0.0147, qe.q_match +2.5087±0.1829, qe.auc -0.1196±0.0087, mis.adv -0.0915±0.0154, scale.adv_n200 -0.1375±0.0220, scale.adv_n500 -0.2270±0.0305, flat.short +0.0000±0.0034
- weak_half_budget: main.adv -0.1718±0.0117, qe.q_match +3.9295±1.5483, qe.auc -0.0610±0.0041, mis.adv -0.1573±0.0107, scale.adv_n200 -0.1775±0.0147, scale.adv_n500 -0.1880±0.0163, flat.short +0.2670±0.0121
- weak_no_anchoring: main.adv -0.0905±0.0109, qe.q_match +2.1922±0.1697, qe.auc -0.0901±0.0077, mis.adv -0.0575±0.0111, scale.adv_n200 -0.1105±0.0157, scale.adv_n500 -0.1570±0.0213, flat.short +0.0000±0.0040

Status of failed entries:
