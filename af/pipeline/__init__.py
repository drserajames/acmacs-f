"""Pipeline driver: runs named steps in dependency order, skipping unchanged ones.

See :mod:`af.pipeline.driver` for how a run proceeds, :mod:`af.pipeline.record` for
what makes a step up to date, and :mod:`af.pipeline.config` for the runner settings
(running from TOML is DORMANT since 5 Dec 2026).
"""

# DORMANT (5 Dec 2026): running a pipeline from TOML, never switched on; see af.pipeline.config.
# from af.pipeline.config import build_pipeline, run_from_config
from af.pipeline.driver import Pipeline, PipelineError, Step, StepContext, StepOutcome
from af.pipeline.record import StepInputMissing

__all__ = [
    "Pipeline",
    "PipelineError",
    "Step",
    "StepContext",
    "StepInputMissing",
    "StepOutcome",
    # "build_pipeline",  # DORMANT (5 Dec 2026)
    # "run_from_config",  # DORMANT (5 Dec 2026)
]
