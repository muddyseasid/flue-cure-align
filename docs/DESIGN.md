# Architecture & Design (`flue_cure_align`)

## 1. Domain Problem & Invariants

Intensive tobacco flue-curing barns monitor upper, middle, and lower rack zones via distributed dry-bulb, wet-bulb, and leaf-moisture sensors partitioned across telemetry shards. In production deployments, the same physical curing window may be processed as:

- single telemetry events arriving online,
- fixed micro-batches from edge concentrators,
- consolidated full-window historical replays,
- out-of-order network arrivals across shards, or
- padded frames containing inactive racks or disconnected probes.

If standard floating-point accumulation or unguarded batch statistics are used, micro-batch splits, shard reordering, or large sensor offsets introduce non-deterministic drift in dehydration rates, trust weights, and damper actuator updates. `flue_cure_align` enforces strict numerical and transactional invariants across all seven domain modules.

## 2. Module Dependency DAG

```text
barn_rack_intake (Layer 0)
        │
        ▼
leaf_moisture_scale (Layer 1)
        │
        ▼
flue_zone_reduce (Layer 2a) ──────┐
        │                         ▼
        ├──────────────────► scald_drift_gate (Layer 2b)
        │                         │
        ▼                         ▼
damper_grad_step (Layer 3a) ◄─────┤
        │                         │
        ▼                         ▼
curing_ckpt_wal (Layer 3b) ◄──────┘
        │
        ▼
cure_parity_probe (Layer 4)
        │
        ▼
pipeline / cli / http_api (Application Layer)
```

Cross-module imports exclusively reference public `contracts.py`, `service.py`, or package `__init__.py` facades. No circular imports or shared utility grab-bags exist.

## 3. Numerical & Transactional Design Decisions

### 3.1 Causal Watermark Fence & Mask Isolation (`barn_rack_intake`)
- Every record is checked against `IntakePolicy.watermark_ts`. Samples with `event_ts > watermark_ts` are masked with `FUTURE_WATERMARK_FENCE` (`mask_weight = 0`) so future curing stages cannot leak into the active window.
- Padding slots, inactive flags, faulty probes, non-finite IEEE-754 values, and out-of-range sentinel readings are zeroed and tagged with `mask_weight = 0`.
- Active and masked records are sorted by the canonical key `(zone, event_ts, shard_id, rack_id, sample_id)`.

### 3.2 Large-Offset Shifted-Center Moments (`leaf_moisture_scale`)
- Raw sensor streams may carry large constant calibration offsets (for example `10^8` to `10^9` raw baseline units). Direct sum-of-squares computation loses lower-order variance bits.
- Each zone accumulates exact arbitrary-precision integer shifted moments `(count, anchor_q, sum_dx_q, sum_dx2_q)` quantized at `10^9` nano-units.
- Merging two moment states shifts both blocks to `min(anchor_a, anchor_b)` using exact integer algebra, making the merged state associative, commutative, and resistant to catastrophic cancellation.
- Empty zone buckets and near-zero variance buckets (`variance <= 1e-12`) fall back to `std = 1.0` and `z_score = 0.0` with explicit guard flags.

### 3.3 Fixed-Point Zone Reduction & Late-Shard Retraction (`flue_zone_reduce`)
- Per-zone and per-shard dehydration rates, dry/wet bulb temperatures, and wet-bulb depressions are quantized into `10^9` fixed-point integer units before accumulation.
- Integer addition is strictly commutative and associative, guaranteeing bit-identical zone totals and SHA-256 canonical digests across single, micro-batch, full-batch, shuffled, and sharded reductions.
- Retracting a late or corrupted shard subtracts its exact integer contribution from the zone accumulators, restoring the exact pre-shard digest with zero floating-point residual.

### 3.4 Overflow-Safe Drift Trust Weighting (`scald_drift_gate`)
- Each shard is scored against the active `CuringCurveRule` for scald risk (excessive dry/wet bulb temperature) and green-lock risk (insufficient temperature and dehydration rate).
- Trust weights shift active shard affinities by `max(affinity)` and clamp exponent arguments to `[-700.0, 0.0]` before exponentiation, preventing overflow on extreme positive magnitudes and zero-division on extreme negative magnitudes.
- Quarantined shards receive exact `0.0` weight; downweighted shards receive a `0.25` damping factor prior to normalization.

### 3.5 Micro-Batch Damper Gradient Alignment & Generational Isolation (`damper_grad_step`)
- Gradient errors relative to the active curing rule targets are accumulated as exact fixed-point integer sums over active records, ensuring single-record, micro-batch, and full-batch accumulation produce identical mean gradients, L2 norm clipping, and step-decayed updates.
- Control states and accumulators carry explicit `rule_version` tags. Switching or rolling back a rule discards pending stale accumulators via `reset_for_version` and rejects cross-version steps.

### 3.6 SQLite WAL Checkpointing & Version Propagation (`curing_ckpt_wal`)
- File-backed stores enable `PRAGMA journal_mode=WAL` and wrap writes in explicit `BEGIN IMMEDIATE` transactions.
- `commit_batch_checkpoint` validates `expected_lock_version` (optimistic locking), deduplicates repeated `batch_key` submissions idempotently, and persists exact integer strings so checkpoints round-trip without precision loss.
- `rollback_to_rule_version` switches the active `barn_rules` entry, bumps `lock_version`, archives prior checkpoints, and initializes clean accumulators for downstream modules.

## 4. Phase-2 Evolution Hooks

1. **Dynamic Mixed Micro-Batch Packing Alignment**: Extend `BarnRackIntakeService.iter_streaming_chunks` and `LeafMoistureScaleService` to unpack ragged variable-length rack frames with per-slot bitmasks while keeping `CureParityProbeService` parity invariant.
2. **Canary Dual-Version Shadow Rollback Isolation**: Add a shadow `rule_version` lane in `CuringCheckpointWalStore` and `FlueCurePipeline` that mirrors incoming batches into an isolated non-actuating checkpoint table to evaluate candidate curing curves before promotion.
3. **Adaptive Outlier Shard Downweighting with Incremental Snapshots**: Extend `ScaldDriftGateService` with exponentially decayed shard reputation stored in `zone_checkpoints` alongside periodic compacted WAL snapshots for long-running multi-day curing cycles.
