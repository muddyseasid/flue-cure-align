# Technical Specification (`flue_cure_align`)

## 1. Runtime & Constraints

- **Language**: Python 3.11+ standard library only (`sqlite3`, `http.server`, `dataclasses`, `decimal`, `hashlib`, `tracemalloc`, `argparse`, `unittest`, `json`, `math`, `threading`).
- **External Dependencies**: None (`requirements.txt` contains comments only; `pyproject.toml` declares `dependencies = []`).
- **Storage**: Embedded SQLite in WAL mode (`PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA foreign_keys=ON`).
- **Memory Complexity**: O(N) streaming chunk processing with bounded per-chunk buffer size (`IntakePolicy.max_chunk_size`) and bounded audit queries (`limit <= 200`).

## 2. Numerical Acceptance Criteria

| Property | Requirement |
| --- | --- |
| Multi-mode parity (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`) | Max absolute delta `<= 1e-12` and identical canonical SHA-256 digest |
| Large-offset feature scaling (`offset = 10^8 .. 10^9`) | Variance error `<= 1e-12`; no catastrophic cancellation |
| Zero-variance & empty-zone handling | Safe `std = 1.0`, `z_score = 0.0`, guard flags set, zero `NaN`/`ZeroDivisionError` |
| Mask isolation (padding, inactive, faulty probe, non-finite, sentinel) | Exact zero contribution to moments, zone totals, shard weights, and gradients |
| Causal watermark fence | Records with `event_ts > watermark_ts` strictly excluded (`future_fenced_count` tracked) |
| Extreme drift trust weighting (`affinity in [-10^6, +10^6]`) | Finite normalized weights summing to `1.0` over non-quarantined shards; quarantined weight `== 0.0` |
| Late-shard retraction | Exact restoration of pre-shard integer totals and canonical digest |
| Version switching & rollback | Cross-version merges/steps raise `RuleVersionMismatchError`; rollback resets stale accumulators |
| Per-rack partition summary | Rack totals keyed by `(rack_id, zone)`; adjacent-rack and cross-zone isolation exact; per-rack digest identical across single/micro/full/shuffled/sharded/padded and per-rack partitions |
| Rack partition + batching equivalence | `rack_canonical_digest` byte-identical for whole-batch and per-rack-partition reduction; masked/empty racks contribute exactly zero |
| Retention adjudication | Compaction preserves zone digest and per-rack totals byte-for-byte; emits a proof-bearing receipt; shards compacted outside the recent window reject retraction with `ShardRetractionUnavailableError` |

## 3. SQLite WAL Schema Specification

- `barn_rules`: Versioned curing curve targets (`target_dry_c`, `target_wet_c`, `target_loss_rate`, scald/green-lock thresholds), `is_active`, and `lock_version`.
- `cure_batches`: Unique `batch_key` ledger recording `rule_version`, `watermark_ts`, active/masked counts, quarantined shards, and `checkpoint_digest` for idempotent replay.
- `zone_checkpoints`: Current and historical checkpoints storing serialized exact integer `ZoneReductionState` and `DamperControlState`, guarded by `lock_version` under `BEGIN IMMEDIATE`.
- `retraction_log`: Append-only audit trail of retracted `shard_id`, `prev_digest`, `new_digest`, and reason.
- `retention_log`: Append-only audit trail of retention adjudications: `mode` (`full_retention`/`compacted`), `cells_before`/`cells_after`, retained/compacted shard lists, exact zone/rack digests before and after, `reason`, and a `proof_digest` sealing the decision. Retention receipts are only written when `mode == compacted`.

## 4. CLI Specification

- `python3 -m flue_cure_align demo [--db PATH]` (alias `run`): Executes end-to-end curing alignment with synthetic faults and scald outlier shard; outputs structured JSON summary.
- `python3 -m flue_cure_align bench [--items N] [--batches B]`: Measures throughput, P95 batch latency (ms), and `tracemalloc` peak memory (KB).
- `python3 -m flue_cure_align fault-replay` (alias `fuzz`): Runs six-mode parity matrix at large offset (`10^7`) plus WAL fault-replay (idempotency, late retraction, optimistic lock rejection, version rollback isolation).
- `python3 -m flue_cure_align serve [--host HOST] [--port PORT] [--db PATH]`: Starts `ThreadingHTTPServer`.

## 5. HTTP API Contract

- `GET /healthz` -> `200 OK`: `{"status": "ok", "service": "flue_cure_align", "active_rule_version": int, "lock_version": int}`
- `GET /routes` -> `200 OK`: `{"routes": [...]}`
- `POST /api/v1/curing/batches` -> `200 OK` / `400` / `409`: Accepts `batch_key`, `watermark_ts`, `records[]`, optional `apply_step`, `expected_lock_version`.
- `GET /api/v1/curing/state` -> `200 OK`: Returns active rule version, lock version, watermark, digest, zone summaries, **per-rack summaries**, damper targets, and quarantined/retracted shards.
- `GET /api/v1/curing/audit?limit=30` -> `200 OK`: Returns bounded audit snapshot including recent retention adjudications.
- `POST /api/v1/curing/rollback` -> `200 OK` / `404` / `409`: Supports registering/activating a new curing curve rule or rolling back to `target_rule_version`.
- `POST /api/v1/curing/retract` -> `200 OK` / `409`: Retracts `shard_id` from active checkpoint. A shard whose rack detail was compacted outside the retention window returns `409 {"error": "retraction_unavailable"}`.

## 6. Phase-2 Extension Contracts

- **Packed Ragged Frame Contract**: Reserve `frame_id` and per-slot bitmask extensions on `IntakePolicy` without breaking `CanonicalRackRecord.canonical_key`.
- **Shadow Rule Lane Contract**: Reserve `shadow_rule_version` column on `zone_checkpoints` to run canary curing curves side-by-side without mutating production `DamperControlState`.
- **Snapshot Compaction Contract**: `RetentionPolicy` plus `FlueZoneReduceService.adjudicate_retention` implement the reserved compaction boundary. Full per-shard rack detail is kept while live cells stay within `full_retention_max_cells` and shards are inside `recent_lookback_s` (always keeping the `min_retained_shards` most recent). Older cells fold into per-rack `RackFixedAccumulator`s, truncating archived shard maps while retaining exact zone integer sums and byte-identical per-rack totals. Each decision carries a `proof_digest` persisted to `retention_log`.
