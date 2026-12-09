"""Padding zero-contribution masking, sentinel sanitization, and variance-floored scaling."""

from .contracts import (
    MaskerConfig,
    MaskedBatchResult,
    MaskedFeatureRecord,
    ScaleGuardError,
)
from .service import OemPadMaskerService

__all__ = [
    "MaskerConfig",
    "MaskedBatchResult",
    "MaskedFeatureRecord",
    "ScaleGuardError",
    "OemPadMaskerService",
]
