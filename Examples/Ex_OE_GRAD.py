"""Gradient-based Output-Error identification example.

The ``OE_mod="GRAD"`` solver minimizes the simulation error using only the
transfer-function coefficients as optimization variables.  This avoids the
per-sample variables of the ``OPT`` multiple-shooting NLP and is therefore
well suited to long time series.
"""

import numpy as np
from scipy.signal import lfilter

from sippy_unipi import system_identification

# Synthetic SISO system: y(k) = B(q)/F(q) u(k-delay) + e(k)
rng = np.random.default_rng(0)
n_samples = 20000
delay = 2
numerator = np.array([0.4, -0.15, 0.05])
denominator = np.array([1.0, -0.8, 0.2])

u = rng.normal(size=n_samples)
# SIPPY convention: the first numerator coefficient multiplies u(k-1-delay)
true_numerator = np.r_[np.zeros(delay + 1), numerator]
y = lfilter(true_numerator, denominator, u)
y += 0.01 * rng.normal(size=n_samples)

model = system_identification(
    y,
    u,
    "OE",
    OE_orders=[3, 2, delay],
    OE_mod="GRAD",
    centering="None",
    stab_cons=True,
    max_iterations=100,
)

print("Estimated numerator:", model.NUMERATOR[0][0])
print("Estimated denominator:", model.DENOMINATOR[0][0])
print("Poles:", np.abs(np.roots(model.DENOMINATOR[0][0])))
print("Vn:", model.Vn)

fit = 100 * (1 - np.linalg.norm(model.Yid.ravel() - y) / np.linalg.norm(y))
print(f"Fit: {fit:.2f}%")
