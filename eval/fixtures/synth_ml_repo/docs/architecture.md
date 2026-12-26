# PulseGrid Architecture Overview

PulseGrid processes synthetic industrial sensor streams (`sensor_alpha`, `sensor_beta`, `sensor_gamma`)
in three pure-Python stages:

1. **Temporal Group Splitting** (`src/splitter.py`):
   Partitions sensor records by `group_id` ordered chronologically so no sensor batch leaks
   between train and validation splits, enforcing a strict `purge_gap` buffer.
2. **Scoring & Metrics** (`src/metrics.py`):
   Computes `weighted_mae` and `macro_f1` with safe handling for zero-weight shards.
3. **Shard Runner** (`src/pipeline.py`):
   Executes deterministic shard evaluation and emits JSON + plain-text logs under `logs/`.
