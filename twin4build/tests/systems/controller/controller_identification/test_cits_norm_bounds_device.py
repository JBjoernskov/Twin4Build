"""An identified controller's onOffSignal normalisation bounds stay on the controller's device when a load writes
them back as values (22 Nov 2026).

``System.populate_config`` writes the bounds back as lists; the setter made CPU tensors of them wherever the
controller lived.  A controller on the GPU then held CPU bounds while its world copies (deep copies made on the GPU)
held GPU ones, and the batching of the two failed (``torch.cat`` across devices): a room's four controllers stayed
unbatched.  The device is checked on PyTorch's ``meta`` device, which needs no GPU.
"""

# Standard library imports
import copy
import unittest

# Third party imports
import torch

# Local application imports
import twin4build
from twin4build.model.model import Model
from twin4build.systems.controller.controller_identification.controller_identification_pi_system import (
    ControllerIdentificationPISystem,
)

twin4build._IS_TESTING = True


def _cits():
    return ControllerIdentificationPISystem(n_sensors=1, n_setpoints=1, n_on_off_signals=2, n_actuators=1, id="cits")


def _move(cits, device):
    """As ``Model.to`` moves a component: the stored tensors replaced, the property not involved."""
    for name in ("_on_off_signal_norm_min", "_on_off_signal_norm_max"):
        cits.__dict__[name] = cits.__dict__[name].to(device)


class TestBoundsKeepTheirDevice(unittest.TestCase):
    def test_values_written_back_land_on_the_bounds_device(self):
        cits = _cits()
        _move(cits, "meta")
        cits.on_off_signal_norm_min = [0.0, 18.0]  # a load's list
        cits.on_off_signal_norm_max = 1.0  # a number
        self.assertEqual(cits.on_off_signal_norm_min.device.type, "meta")
        self.assertEqual(cits.on_off_signal_norm_max.device.type, "meta")
        self.assertEqual(tuple(cits.on_off_signal_norm_min.shape), (2,))
        self.assertEqual(tuple(cits.on_off_signal_norm_max.shape), (2,))

    def test_a_tensor_keeps_its_own_device(self):
        cits = _cits()
        cits.on_off_signal_norm_min = torch.zeros(2, device="meta")
        self.assertEqual(cits.on_off_signal_norm_min.device.type, "meta")

    def test_on_the_cpu_values_are_as_before(self):
        cits = _cits()
        cits.on_off_signal_norm_min = [0.0, 18.0]
        torch.testing.assert_close(cits.on_off_signal_norm_min, torch.tensor([0.0, 18.0], dtype=cits.on_off_signal_norm_min.dtype))

    def test_an_original_and_its_copy_stack_after_a_write_back(self):
        """The batching's stack of the instances' bounds (``Model._stack_instance_attrs``) across an original whose
        bounds a load wrote back and a copy made after the move."""
        original = _cits()
        _move(original, "meta")
        twin = copy.deepcopy(original)
        original.on_off_signal_norm_min = [0.0, 18.0]
        original.on_off_signal_norm_max = [1.0, 24.0]
        meta = _cits()
        meta.n_c = 2
        Model._stack_instance_attrs(meta, [original, twin])  # raised "Expected all tensors to be on the same device"
        self.assertEqual(tuple(meta.on_off_signal_norm_min.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
