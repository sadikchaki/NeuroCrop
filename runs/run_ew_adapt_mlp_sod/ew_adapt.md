Rules: global = chosen on the training compartments' later weeks; site rule = re-chosen on each test site's baseline week; site guard = global, made stricter only if the baseline week is noisy.

Test: compartments Reference, TheAutomators, from 2020-03-23 + 7-day baseline (never trained on). Mean ± SD over seeds x compartments. Clean = real readings; stress = added pattern (semi-synthetic). Warned = alert sent before onset.

| method | rule | false alerts/week (clean) | warned, full | warned, half | warned, slow 12 h | lead, full |
|---|---|---|---|---|---|---|
| current live model (simulator-trained) | p>=0.9, 2 windows | 38.3 | 79% | 78% | 81% | 101 min |
| mlp_sod | global rule no cooldown | 0.27 ± 0.25 | 100% | 99% | 72% | 79 min |
| mlp_sod | global rule | 0.27 ± 0.25 | 99% | 98% | 72% | 79 min |
| mlp_sod | site rule | 0.67 ± 0.27 | 97% | 95% | 81% | 85 min |
| mlp_sod | site guard | 0.18 ± 0.17 | 99% | 98% | 65% | 76 min |
