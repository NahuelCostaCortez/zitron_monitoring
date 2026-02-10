"""Pipeline primitives shared across analysis domains."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol

from .caching import ArtifactCache
from .config import CampaignConfig


@dataclass
class PipelineArtifact:
    """Metadata describing a persisted intermediate result."""

    name: str
    path: Path
    description: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class PipelineContext:
    """Objects shared by every pipeline step."""

    config: CampaignConfig
    cache: ArtifactCache
    logger: logging.Logger


class StepRunner(Protocol):
    """Callable protocol for pipeline steps."""

    def __call__(self, pipeline: "BasePipeline", force: bool) -> PipelineArtifact | None: ...


@dataclass(frozen=True)
class PipelineStep:
    """Lightweight descriptor for an ordered pipeline step."""

    name: str
    produces: str
    runner: StepRunner
    description: str = ""


class BasePipeline:
    """Base class that orchestrates ordered pipeline steps."""

    def __init__(self, context: PipelineContext):
        self.context = context
        self._artifacts: dict[str, PipelineArtifact] = {}

    def steps(self) -> Iterable[PipelineStep]:
        """Return the ordered sequence of steps to execute."""
        raise NotImplementedError

    def run(self, force: bool = False) -> dict[str, PipelineArtifact]:
        """Execute every configured step and return generated artifacts."""
        artifacts: dict[str, PipelineArtifact] = {}
        for step in self.steps():
            self.context.logger.debug("Running pipeline step '%s'", step.name)
            artifact = step.runner(self, force)
            if artifact:
                artifacts[step.produces] = artifact
                self._artifacts[step.produces] = artifact
        return artifacts

    def last_artifacts(self) -> dict[str, PipelineArtifact]:
        """Return artifacts from the most recent run."""
        return self._artifacts
