"""A start value outside its bound by float32 rounding only is taken as the bound.

A model whose parameters are float32 hands back a value fitted onto a float64 bound rounded to the nearest float32,
which can lie just outside the bound; the bound check refused such a start.  A start further outside is still refused.
"""

# Standard library imports
import unittest

# Third party imports
import numpy as np

# Local application imports
from twin4build.estimator.estimator import _ROUNDING_SLACK, _snap_rounded_to_bounds


class TestStartValueRounding(unittest.TestCase):
    def test_a_float32_rounded_bound_is_the_bound(self):
        lb = np.array([0.1, -3.0, 2.0e-4, 1.0])
        ub = np.array([0.9, 5.0, 1.0, 7.3])
        # each start at a bound, as a float32 model holds it
        x0 = np.array([np.float32(0.1), np.float32(5.0), np.float32(2.0e-4), np.float32(7.3)], dtype=np.float64)
        self.assertTrue(np.any((x0 < lb) | (x0 > ub)), "the case needs a start outside a bound")
        snapped = _snap_rounded_to_bounds(x0, lb, ub)
        self.assertTrue(np.all((snapped >= lb) & (snapped <= ub)))
        outside = (x0 < lb) | (x0 > ub)
        np.testing.assert_array_equal(snapped[outside], np.where(x0 < lb, lb, ub)[outside])
        np.testing.assert_array_equal(snapped[~outside], x0[~outside])

    def test_a_start_further_outside_is_left_for_the_bound_check(self):
        lb = np.array([1.0, 0.0])
        ub = np.array([2.0, 1.0])
        x0 = np.array([1.0 - 10 * _ROUNDING_SLACK, -1e-12])  # beyond the slack; a zero bound has none
        np.testing.assert_array_equal(_snap_rounded_to_bounds(x0, lb, ub), x0)

    def test_starts_inside_and_infinite_bounds_are_unchanged(self):
        lb = np.array([-np.inf, 0.0, 1.0])
        ub = np.array([np.inf, np.inf, 3.0])
        x0 = np.array([-1e30, 5.0, 2.0])
        np.testing.assert_array_equal(_snap_rounded_to_bounds(x0, lb, ub), x0)


if __name__ == "__main__":
    unittest.main()
