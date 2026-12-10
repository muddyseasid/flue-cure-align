> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Flue Cure Align (`flue_cure_align`)

Standalone Python 3.11 standard-library backend for intensive tobacco curing barn telemetry alignment: deterministic micro-batch and multi-shard moisture-loss aggregation, shifted-center moment scaling, scald/green-lock thermal drift trust gating, damper gradient accumulation, and SQLite WAL rule-version checkpointing.

## Quick Start (Pure Python 3.11)

Zero third-party dependencies are required. Run all tests and CLI subcommands directly with Python 3.11+:

```bash
# Run full unit test suite (sub-second execution)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Optional: run with pytest if installed
pytest -q

# Execute end-to-end synthetic curing alignment demo
PYTHONPATH=src python3 -m flue_cure_align demo

# Run streaming throughput, P95 latency, and tracemalloc peak memory benchmark
PYTHONPATH=src python3 -m flue_cure_align bench --items 800 --batches 10

# Verify six-mode batch parity (single/micro/full/shuffled/sharded/padded) and WAL fault replay
PYTHONPATH=src python3 -m flue_cure_align fault-replay

# Start local HTTP JSON server
PYTHONPATH=src python3 -m flue_cure_align serve --host 127.0.0.1 --port 8000
```

## Architecture & Seven Domain Modules

The codebase is organized as a strict directed acyclic graph (DAG) of seven independent domain subpackages under `src/flue_cure_align/`, each exposing explicit `contracts.py` and `service.py` public facades:

1. `barn_rack_intake`: Rack probe intake validation, empty-rack/padding/faulty-probe masking, causal watermark fencing (preventing future-window leakage), canonical deterministic ordering, and bounded streaming chunk iteration.
2. `leaf_moisture_scale`: Exact integer-scaled shifted-center moment accumulation protecting against large-offset precision loss, zero-variance/empty-bucket guards, and strict masked-row zero-contribution isolation.
3. `flue_zone_reduce`: Upper/middle/lower curing-zone micro-batch and shard reduction using `10**9` fixed-point integer arithmetic so single-record, micro-batch, full-batch, shuffled, and sharded paths produce identical digests and support exact late-shard retraction. Also maintains exact per-rack partition cells (`rack_canonical_digest`) for isolated per-rack dehydration summaries, and adjudicates a retention boundary that compacts old shard detail into per-rack totals with byte-identical results and proof-bearing receipts.
4. `scald_drift_gate`: Scald and green-lock thermal risk classification, overflow/underflow-safe shifted-max trust weighting, and outlier shard downweighting or quarantine.
5. `damper_grad_step`: Exact fixed-point micro-batch gradient accumulation for intake damper, exhaust damper, and fan frequency offset with L2 norm clipping, step-decayed learning rate, actuator bounds clamping, and rule-version generational isolation.
6. `curing_ckpt_wal`: Thread-safe SQLite WAL persistence (`barn_rules`, `cure_batches`, `zone_checkpoints`, `retraction_log`) with `BEGIN IMMEDIATE` optimistic locking, idempotent batch key deduplication, late-shard retraction recording, and version rollback that isolates stale accumulators.
7. `cure_parity_probe`: Six-mode parity verifier, WAL fault-replay harness, and `tracemalloc` linear-memory streaming benchmark.

Top-level orchestration lives in `pipeline.py`, `cli.py`, and `http_api.py`, propagating the active curing rule version from `curing_ckpt_wal` consistently across `flue_zone_reduce`, `scald_drift_gate`, and `damper_grad_step`.

## HTTP API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Service liveness, active rule version, and current lock version |
| `GET` | `/routes` | JSON catalog of registered endpoints |
| `POST` | `/api/v1/curing/batches` | Ingest, align, drift-gate, step dampers, and commit a curing batch |
| `GET` | `/api/v1/curing/state` | Inspect active rule version, zone metrics, per-rack metrics, damper targets, and checkpoint digest |
| `GET` | `/api/v1/curing/audit` | Query bounded recent committed batches, shard retractions, retention receipts, and rule versions |
| `POST` | `/api/v1/curing/rollback` | Register/activate a curing rule version or roll back while isolating stale accumulators |
| `POST` | `/api/v1/curing/retract` | Retract a late or corrupted shard from the active zone checkpoint (`409 retraction_unavailable` if its detail was archived by retention) |

## Planned Phase-2 Evolution Hooks

Further architectural extension points are documented in `docs/DESIGN.md` and `docs/SPEC.md`:

- **Dynamic Mixed Micro-Batch Packing Alignment**: Variable-length rack frames packed with per-slot validity bitmasks while maintaining exact equivalence to unpacked batches.
- **Canary Dual-Version Shadow Rollback Isolation**: Parallel evaluation of a candidate curing curve rule alongside the production rule with zero shared accumulator state.
- **Adaptive Outlier Shard Downweighting & Incremental Snapshots**: Time-decayed shard reliability tracking combined with periodic compacted checkpoint snapshots.

## Optional Container Deployment

To launch the service in an isolated Python 3.11 container mapped to host port `18450`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18450/healthz
```
