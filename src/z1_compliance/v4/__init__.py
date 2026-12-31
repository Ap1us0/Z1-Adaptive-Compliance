"""V4 Adaptive Compliance Control stack for Unitree Z1 with free-body T-paddle.

Key upgrades over V3:
  1. Official gripperStator inertia & realistic low gripper friction (v4_t_paddle.xml).
  2. True 500 Hz inner admittance + DLS-IK + gravity feedforward control loop
     (decoupled from 25-50 Hz RL outer loop; 50 Hz ablation supported).
  3. Passivity-constrained variable admittance (Energy Tank + Kronander-Billard bound
     + displacement anti-windup).
  4. De Luca Generalized Momentum Observer (GMO) with 3D linear Jacobian projection
     (eliminates velocity differentiation and F_z cross-talk), alongside Oracle and
     legacy DynamicsResidual for fair 3-way ablation.
  5. Zero hardcoded dt constants: all filters and timers parameterized in physical units (Hz, s).
  6. 8-regime adaptive benchmark suite + Rule-Based adaptive baseline.
"""

from z1_compliance.v4.admittance import (
    GAIN_HIGH,
    GAIN_INITIAL,
    GAIN_LOW,
    GAIN_RATE,
    PassivePlanarAdmittance,
    VIRTUAL_MASS,
    compute_kb_max_kdot,
)
from z1_compliance.v4.force_estimators import (
    DynamicsResidualEstimator,
    ForceEstimate,
    GeneralizedMomentumObserver,
    OracleForceEstimator,
    lpf_alpha,
)

__all__ = [
    "VIRTUAL_MASS",
    "GAIN_LOW",
    "GAIN_HIGH",
    "GAIN_INITIAL",
    "GAIN_RATE",
    "PassivePlanarAdmittance",
    "compute_kb_max_kdot",
    "ForceEstimate",
    "OracleForceEstimator",
    "DynamicsResidualEstimator",
    "GeneralizedMomentumObserver",
    "lpf_alpha",
]
