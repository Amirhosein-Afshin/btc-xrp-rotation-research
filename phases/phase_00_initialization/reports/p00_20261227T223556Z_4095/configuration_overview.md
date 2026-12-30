# Configuration overview

| File | Controls |
|---|---|
| `project_config.yaml` | Capital, timeframe, seeds, partitions, nested walk-forward, forward test |
| `data_config.yaml` | Sample, sources, datasets, publication delays, quality limits |
| `feature_config.yaml` | Feature definitions and which ones version 1 uses |
| `model_config.yaml` | Model output and defaults of the three version 1 models |
| `backtest_config.yaml` | Target, costs of both routes, exchange filters, decision rule |
| `optimization_config.yaml` | Search budget and ranges |
| `evaluation_config.yaml` | Selection score, benchmarks, metrics and both gates |
| `phase_manifest.yaml` | Phase order, prerequisites, gates, deliverables, completion criteria |

## Derived values

| Quantity | Value |
|---|---|
| sample days | 3105 |
| hourly bars if complete | 74520 |
| provisional test start | 2025-03-20T00+00:00 |
| independent windows development | 2484 |
| independent windows test | 621 |
| one way rotation cost bps | 27.0 |
| one way cost direct route bps | 15.5 |
| round trip cost bps | 54.0 |
| label span bars | 25 |
| planned search trials | 110 |
| features defined | 46 |
| core columns used | 15 |

These values follow from the proposed settings. They are not market results.
