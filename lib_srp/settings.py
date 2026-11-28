"""Runtime configuration for one sampling pass."""

import dataclasses

from .curves import DEFAULT_PERTURB_CURVE, DEFAULT_SUBSTEPS_CURVE


@dataclasses.dataclass
class SrpSettings:
    enabled: bool = True
    max_substeps: int = 3
    substeps_curve: str = DEFAULT_SUBSTEPS_CURVE
    perturb_strength_scale: float = 1.0
    perturb_curve: str = DEFAULT_PERTURB_CURVE
    uncertainty_metric: str = "l1_mean"
    uncertainty_threshold: float = 0.25
    certain_percentage: float = 0.999
    base_sampler: str = "Euler"
    seed: int = -1  # -1 => derive from the generation seed
    verbose: bool = False
