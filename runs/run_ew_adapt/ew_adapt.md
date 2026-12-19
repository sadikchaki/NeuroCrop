Rules: global = chosen on the training compartments' later weeks; site rule = re-chosen on each test site's baseline week; site guard = global, made stricter only if the baseline week is noisy.

Test: compartments Reference, TheAutomators, from 2020-03-23 + 7-day baseline (never trained on). Mean ± SD over seeds x compartments. Clean = real readings; stress = added pattern (semi-synthetic). Warned = alert sent before onset.

| method | rule | false alerts/week (clean) | warned, full | warned, half | warned, slow 12 h | lead, full |
|---|---|---|---|---|---|---|
| current live model (simulator-trained) | p>=0.9, 2 windows | 38.3 | 79% | 78% | 81% | 101 min |
| snn_sod | global rule no cooldown | 0.22 ± 0.23 | 100% | 98% | 75% | 58 min |
| snn_sod | global rule | 0.22 ± 0.23 | 100% | 98% | 75% | 58 min |
| snn_sod | site rule | 1.97 ± 0.96 | 95% | 94% | 98% | 78 min |
| snn_sod | site guard | 0.22 ± 0.23 | 100% | 98% | 75% | 58 min |
| logreg | global rule no cooldown | 4.21 ± 2.75 | 88% | 65% | 96% | 68 min |
| logreg | global rule | 2.71 ± 1.53 | 85% | 62% | 97% | 67 min |
| logreg | site rule | 5.07 ± 1.08 | 81% | 65% | 96% | 65 min |
| logreg | site guard | 2.71 ± 1.53 | 85% | 62% | 97% | 67 min |
| mlp | global rule no cooldown | 1.99 ± 1.72 | 95% | 58% | 59% | 71 min |
| mlp | global rule | 1.55 ± 1.34 | 91% | 53% | 58% | 71 min |
| mlp | site rule | 5.51 ± 1.68 | 86% | 80% | 86% | 95 min |
| mlp | site guard | 1.55 ± 1.34 | 91% | 53% | 58% | 71 min |
| gru | global rule no cooldown | 5.56 ± 2.35 | 94% | 81% | 96% | 81 min |
| gru | global rule | 4.53 ± 1.73 | 91% | 78% | 96% | 80 min |
| gru | site rule | 5.72 ± 1.44 | 86% | 77% | 94% | 88 min |
| gru | site guard | 4.53 ± 1.73 | 91% | 78% | 96% | 80 min |

snn_sod on the 11 simulated weeks (global rule): warned 75%, false alerts/week 0.00 (events on each week's first day have no 'yesterday' and are not scored)
