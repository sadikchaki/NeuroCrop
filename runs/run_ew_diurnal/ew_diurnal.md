Inputs = change vs same time yesterday. Mean over seeds [42, 43, 44].

| method | sim: warned / events | sim: mean lead | sim: false alerts/wk | real clean: alerts/wk | real+stress full: alerted | half |
|---|---|---|---|---|---|---|
| snn_sod_diurnal | 39.0 / 44 | 83 min | 2.30 | 20.03 ± 0.91 | 93% | 95% |
| snn_sod_diurnal + site baseline | 39.0 / 44 | 83 min | 2.30 | 8.76 ± 1.17 | 91% | 93% |
| snn_delta_diurnal | 36.7 / 44 | 82 min | 6.65 | 19.08 ± 2.74 | 94% | 96% |
| mlp_delta_diurnal | 35.7 / 44 | 71 min | 2.58 | 17.28 ± 2.95 | 93% | 94% |
