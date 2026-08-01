"""laser-dengue: 4-serotype dengue ABM with ADE + serotype rotation.

Per-agent 4-bit exposure history + secondary-infection flag reproduces
the empirically observed serotype rotation pattern. Secondary
heterotypic infections are `PHI_ADE`× more transmissible than
primaries.

Import points:
    from laser_dengue import run_model, DEFAULTS, metrics
"""

from .model import DEFAULTS, metrics, run_model

__all__ = ["DEFAULTS", "metrics", "run_model"]
