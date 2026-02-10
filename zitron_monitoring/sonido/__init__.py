"""Audio processing and analysis module."""

from . import processing, visualization, reports
from .pipeline import AcousticPipeline
from .interaction import (
    InteractionConfig,
    InteractionResult,
    PairInteractionAnalyzer,
    compare_direct_vs_inverse,
    summarize_interaction,
)

__all__ = [
    "AcousticPipeline",
    "InteractionConfig",
    "InteractionResult",
    "PairInteractionAnalyzer",
    "compare_direct_vs_inverse",
    "processing",
    "reports",
    "summarize_interaction",
    "visualization",
]
