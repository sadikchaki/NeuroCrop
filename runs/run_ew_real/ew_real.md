Real greenhouse sensors (AGC 2019), 128 compartment-weeks after a 7-day baseline.
Clean = real data, no labels, every alert counted. Detection = real data + simulator stress pattern (semi-synthetic), 5 onsets/week; 'alerted' = message before onset.

| method | alerts/week on clean real data | firing windows | alerted, full stress | alerted, half stress |
|---|---|---|---|---|
| threshold | 2.00 | 2.4% | 1% | 1% |
| live_snn_sod_tuned | 33.22 | 35.1% | 100% | 99% |
| live_snn_sod_tuned_site | 18.53 | 15.8% | 100% | 98% |
| snn | 20.35 ± 6.60 | 22.6% | 100% | 100% |
| snn_sod | 34.83 ± 2.58 | 62.6% | 100% | 100% |
| snn_sod_site | 30.31 ± 2.26 | 31.7% | 100% | 100% |
| logreg | 0.00 ± 0.00 | 0.0% | 0% | 0% |
| mlp_raw | 0.54 ± 0.74 | 0.2% | 13% | 1% |
| mlp_delta | 9.65 ± 4.93 | 7.7% | 100% | 100% |
| gru | 4.06 ± 5.70 | 6.8% | 5% | 7% |

Site thresholds (trained: 0.5, 2, 0.5, 15): AICU [0.5, 2.5, 0.5, 71.25]; Automatoes [0.5, 3.0, 0.5, 127.5]; Digilog [0.5, 2.5, 0.75, 131.25]; IUACAAS [0.5, 2.5, 0.5, 112.5]; Reference [0.5, 2.5, 0.5, 67.5]; TheAutomators [0.5, 2.5, 0.5, 78.75]
