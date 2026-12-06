| entry | status | rank raw (±SE) | rank norm (±SE) | main.adv | main.adv_n200 | main.adv_n500 | qe.q_match | qe.auc | mis.adv | flat.short |
|---|---|---|---|---|---|---|---|---|---|---|
| better_kl | ok | +0.0222 ± 0.0182 | +0.143 ± 0.056 | 0.1537 | 0.1715 | 0.2398 | 4.1719 | 0.6756 | 0.1155 | 0.0000 |
| better_kl_fullfpr | ok | +0.0137 ± 0.0159 | +0.171 ± 0.054 | 0.1589 | 0.1770 | 0.2328 | 4.2125 | 0.6768 | 0.1131 | 0.0000 |
| better_kl_fullfpr_selfcal | ok | +0.0032 ± 0.0168 | +0.147 ± 0.060 | 0.1559 | 0.1685 | 0.2308 | 4.2465 | 0.6747 | 0.1315 | 0.0000 |
| better_selfcal | ok | -0.0082 ± 0.0141 | +0.046 ± 0.043 | 0.1551 | 0.1623 | 0.2200 | 4.2576 | 0.6734 | 0.1228 | 0.0010 |
| gp_belief | ok | +0.0000 | +0.000 | 0.1554 | 0.1635 | 0.2218 | 4.2118 | 0.6750 | 0.0980 | 0.0000 |
| gp_entropy | ok | -0.8753 ± 0.0389 | -3.392 ± 0.153 | 0.0514 | 0.0200 | -0.0323 | 6.7601 | 0.5539 | 0.0079 | 0.0000 |
| weak_half_budget | ok | -1.2763 ± 0.2461 | -4.286 ± 0.187 | -0.0135 | -0.0325 | 0.0155 | 8.1479 | 0.6150 | -0.0524 | 0.2642 |
| weak_no_anchoring | ok | -0.7225 ± 0.0321 | -2.601 ± 0.115 | 0.0606 | 0.0517 | 0.0637 | 6.4035 | 0.5780 | 0.0454 | 0.0000 |

PSC final F1 by group: main 0.7301, mismatch 0.7216, n200 0.7085, n500 0.5717, flat 0.7927

Paired SE of per-metric differences vs gp_belief (episode bootstrap):
- better_kl: main.adv -0.0016±0.0032, main.adv_n200 +0.0080±0.0044, main.adv_n500 +0.0180±0.0078, qe.q_match -0.0398±0.0659, qe.auc +0.0006±0.0029, mis.adv +0.0175±0.0049, flat.short +0.0000±0.0020
- better_kl_fullfpr: main.adv +0.0035±0.0035, main.adv_n200 +0.0135±0.0057, main.adv_n500 +0.0110±0.0062, qe.q_match +0.0007±0.0570, qe.auc +0.0018±0.0028, mis.adv +0.0151±0.0044, flat.short +0.0000±0.0021
- better_kl_fullfpr_selfcal: main.adv +0.0005±0.0034, main.adv_n200 +0.0050±0.0061, main.adv_n500 +0.0090±0.0079, qe.q_match +0.0347±0.0595, qe.auc -0.0003±0.0029, mis.adv +0.0335±0.0062, flat.short +0.0000±0.0025
- better_selfcal: main.adv -0.0002±0.0033, main.adv_n200 -0.0012±0.0043, main.adv_n500 -0.0018±0.0037, qe.q_match +0.0459±0.0519, qe.auc -0.0015±0.0020, mis.adv +0.0247±0.0049, flat.short +0.0010±0.0029
- gp_entropy: main.adv -0.1040±0.0098, main.adv_n200 -0.1435±0.0156, main.adv_n500 -0.2540±0.0225, qe.q_match +2.5483±0.1294, qe.auc -0.1211±0.0061, mis.adv -0.0901±0.0095, flat.short +0.0000±0.0025
- weak_half_budget: main.adv -0.1689±0.0080, main.adv_n200 -0.1960±0.0104, main.adv_n500 -0.2062±0.0113, qe.q_match +3.9362±0.9826, qe.auc -0.0600±0.0027, mis.adv -0.1504±0.0081, flat.short +0.2642±0.0081
- weak_no_anchoring: main.adv -0.0948±0.0076, main.adv_n200 -0.1118±0.0104, main.adv_n500 -0.1580±0.0145, qe.q_match +2.1917±0.1116, qe.auc -0.0970±0.0049, mis.adv -0.0526±0.0085, flat.short +0.0000±0.0023

Status of failed entries:
