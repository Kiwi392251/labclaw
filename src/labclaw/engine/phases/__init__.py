"""Research phase handlers for the staged state machine."""

from labclaw.engine.phases.analyze import build_analyze_phase
from labclaw.engine.phases.experiment import build_experiment_phase
from labclaw.engine.phases.literature import build_literature_phase
from labclaw.engine.phases.plan import build_plan_phase

__all__ = [
    "build_analyze_phase",
    "build_experiment_phase",
    "build_literature_phase",
    "build_plan_phase",
]
