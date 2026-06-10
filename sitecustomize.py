"""Runtime compatibility shims for external experiment launches.

This file is imported automatically by Python when the MVREC workspace is on
PYTHONPATH. Keep it limited to environment-level compatibility fixes so MVAD
source code and evaluator logic remain unchanged.
"""

import numpy as np


if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
	np.trapz = np.trapezoid
