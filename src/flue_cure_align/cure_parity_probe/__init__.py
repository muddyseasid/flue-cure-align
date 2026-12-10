"""Public facade for cure_parity_probe."""

from flue_cure_align.cure_parity_probe.contracts import (
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityMatrixReport,
    StreamingBenchmarkReport,
)
from flue_cure_align.cure_parity_probe.service import (
    CureParityProbeService,
    generate_synthetic_curing_samples,
)

__all__ = [
    "CureParityProbeService",
    "FaultReplayReport",
    "ModeExecutionSnapshot",
    "ParityMatrixReport",
    "StreamingBenchmarkReport",
    "generate_synthetic_curing_samples",
]
