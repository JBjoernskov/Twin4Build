"""The compiled open-loop fit gives what the loop law written with numpy arrays gives.

The rewire's gain search runs the PI law over every sample of a pairing's span for every gain pair; it is compiled
(``loop_fit``'s numba kernels).  Here the law is written out with numpy arrays, as ``loop_fit`` held it before, and
the compiled one must match it: the commands to the last bit, the search's RMSE per gain pair to rounding, and the
fits (gains, direction, a max loop's setpoint) exactly.  Cases: gated and ungated, joined by max to a first loop's
command, unscored samples, the proportional loop, limits other than 0-1.
"""

# Standard library imports
import unittest

# Third party imports
import numpy as np

# Local application imports
from twin4build.systems.controller.controller_identification import loop_fit
from twin4build.systems.controller.controller_identification.loop_fit import (
    KAPPA_GRID,
    TI_GRID,
    fit_max_loop,
    fit_pi,
    pi_outputs,
)

STEP = 600.0
N = 6 * 144


def reference_outputs(e, kp, Ti, h, lower=0.0, upper=1.0):
    """The law written with numpy arrays, a sample at a time over every gain pair."""
    kp = np.asarray(kp, dtype=np.float64).reshape(-1)
    Ti = np.asarray(Ti, dtype=np.float64).reshape(-1)
    ki = np.where(np.isfinite(Ti), kp * h / np.where(np.isfinite(Ti), Ti, 1.0), 0.0)
    integral = np.zeros(kp.size)
    out = np.empty((e.size, kp.size))
    for t in range(e.size):
        p = kp * e[t]
        integral = np.minimum(np.maximum(integral + ki * e[t], np.minimum(integral, lower - p)), np.maximum(integral, upper - p))
        out[t] = np.clip(p + integral, lower, upper)
    return out


def reference_rmse(u, e, kp, Ti, h, *, gate, park, lower, upper, base, scored):
    outputs = reference_outputs(e, kp, Ti, h, lower, upper)
    if base is not None:
        outputs = np.maximum(outputs, base[:, None])
    if gate is not None:
        outputs = np.where(gate[:, None], outputs, park)
    residual = outputs[scored] - u[scored, None]
    return np.sqrt(np.mean(residual**2, axis=0))


def grid():
    kappa, Ti = np.meshgrid(KAPPA_GRID, TI_GRID, indexing="ij")
    return kappa.ravel(), Ti.ravel()


def series(seed):
    """A room temperature about a setback schedule, the valve command of a PI on it (gated off at night, noisy, a
    few samples unlogged)."""
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    day = ((t % 144) / 6.0 >= 7) & ((t % 144) / 6.0 < 17)
    setpoint = np.where(day, 21.0, 19.0)
    temperature = 20.0 + 1.5 * np.sin(2 * np.pi * t / 144) + np.cumsum(rng.normal(0, 0.03, N))
    command = reference_outputs(setpoint - temperature, np.array([0.4]), np.array([3600.0]), STEP)[:, 0]
    u = np.where(day, np.clip(command + rng.normal(0, 0.02, N), 0.0, 1.0), 0.0)
    u[rng.random(N) < 0.03] = np.nan
    return u, setpoint, temperature, day


class TestCompiledLaw(unittest.TestCase):
    def test_the_commands_to_the_last_bit(self):
        rng = np.random.default_rng(0)
        e = np.cumsum(rng.normal(0, 0.1, N))
        kappa, Ti = grid()
        for lower, upper in ((0.0, 1.0), (-0.5, 2.0)):
            with self.subTest(lower=lower, upper=upper):
                np.testing.assert_array_equal(pi_outputs(e, kappa, Ti, STEP, lower, upper),
                                              reference_outputs(e, kappa, Ti, STEP, lower, upper))

    def test_the_search_rmse_per_gain_pair(self):
        u, setpoint, temperature, day = series(1)
        e = setpoint - temperature
        scored = np.isfinite(u)
        base = np.clip(0.3 * (temperature - 21.0), 0.0, 1.0)
        kappa, Ti = grid()
        for gate in (None, day):
            for joined in (None, base):
                with self.subTest(gated=gate is not None, joined=joined is not None):
                    kw = dict(gate=gate, park=0.0, lower=0.0, upper=1.0, base=joined, scored=scored)
                    np.testing.assert_allclose(loop_fit._rmse(u, e, kappa, Ti, STEP, **kw),
                                               reference_rmse(u, e, kappa, Ti, STEP, **kw), rtol=1e-12, atol=0.0)


class TestFitsAsBefore(unittest.TestCase):
    """The fits on the compiled law pick the gains, direction and setpoint the numpy law picks."""

    def setUp(self):
        self.compiled = (loop_fit._rmse, loop_fit.pi_outputs)

    def tearDown(self):
        loop_fit._rmse, loop_fit.pi_outputs = self.compiled

    def reference(self, fit, *args, **kwargs):
        """``fit`` run on the numpy law."""
        loop_fit._rmse, loop_fit.pi_outputs = reference_rmse, reference_outputs
        try:
            return fit(*args, **kwargs)
        finally:
            loop_fit._rmse, loop_fit.pi_outputs = self.compiled

    def assert_same_fit(self, compiled, reference):
        self.assertEqual((compiled.kp, compiled.Ti, compiled.is_reverse, compiled.setpoint, compiled.n),
                         (reference.kp, reference.Ti, reference.is_reverse, reference.setpoint, reference.n))
        self.assertAlmostEqual(compiled.rmse, reference.rmse, delta=1e-12 * max(reference.rmse, 1e-300))
        np.testing.assert_array_equal(compiled.command, reference.command)
        np.testing.assert_array_equal(compiled.output, reference.output)

    def test_a_pair(self):
        for seed in range(3):
            u, setpoint, temperature, day = series(seed)
            for gate in (None, day):
                with self.subTest(seed=seed, gated=gate is not None):
                    self.assert_same_fit(fit_pi(u, setpoint, temperature, STEP, gate=gate),
                                         self.reference(fit_pi, u, setpoint, temperature, STEP, gate=gate))

    def test_a_loop_joined_by_max(self):
        u, setpoint, temperature, day = series(4)
        first = fit_pi(u, setpoint, temperature, STEP, gate=day)
        co2 = 450.0 + 300.0 * np.clip(np.sin(2 * np.pi * np.arange(N) / 144), 0.0, None)
        self.assert_same_fit(fit_max_loop(u, co2, first.command, STEP, gate=day),
                             self.reference(fit_max_loop, u, co2, first.command, STEP, gate=day))

    def test_the_proportional_loop(self):
        u, setpoint, temperature, _ = series(5)
        kp = np.array([0.2, 1.0, 5.0])
        e = setpoint - temperature
        np.testing.assert_array_equal(pi_outputs(e, kp, np.full(3, np.inf), STEP),
                                      np.clip(kp[None, :] * e[:, None], 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
