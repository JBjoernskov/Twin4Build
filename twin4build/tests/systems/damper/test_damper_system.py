# Standard library imports
import datetime
import unittest

# Third party imports
import torch
from dateutil import tz

# Local application imports
# Set test flag
import twin4build
from twin4build.systems.damper.damper_system import DamperSystem

twin4build._IS_TESTING = True


class TestDamperTorchSystem(unittest.TestCase):
    def setUp(self):
        self.damper = DamperSystem(id="test_damper", a=1.0, nominalAirFlowRate=0.5)

    def test_initialization(self):
        """Test damper system initialization."""
        self.assertIsNotNone(self.damper)
        self.assertEqual(self.damper.id, "test_damper")

    def test_do_step(self):
        """Test damper system do_step method."""
        # Initialize
        start_time = [datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)]
        end_time = [datetime.datetime(2023, 1, 1, 1, 40, 0, tzinfo=tz.UTC)]
        step_size = [600]
        self.damper.initialize(
            start_time=start_time, end_time=end_time, step_size=step_size
        )

        # Set input
        self.damper.input["damperPosition"].set(torch.tensor([0.5]), i_t=0)

        # Execute a time step
        datetime_val = datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)
        self.damper.do_step(
            second_time=0, date_time=datetime_val, step_size=600, step_index=0
        )

        # Check that output was calculated
        airflow = self.damper.output["airFlowRate"].get()
        self.assertIsNotNone(airflow)
        self.assertGreater(airflow.item(), 0)

    def test_airflow_calculation(self):
        """Test that damper calculates airflow correctly."""
        start_time = [datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)]
        end_time = [datetime.datetime(2023, 1, 1, 1, 40, 0, tzinfo=tz.UTC)]
        step_size = [600]
        self.damper.initialize(
            start_time=start_time, end_time=end_time, step_size=step_size
        )

        # At 100% position, should give nominal airflow
        self.damper.input["damperPosition"].set(torch.tensor([1.0]), i_t=0)
        self.damper.do_step(
            second_time=0,
            date_time=datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC),
            step_size=600,
            step_index=0,
        )

        airflow = self.damper.output["airFlowRate"].get().item()
        self.assertAlmostEqual(airflow, 0.5, places=2)

    def test_offset_c_is_the_closed_damper_flow(self):
        """``c`` tied (default): zero flow when closed, ``c`` not estimable,
        and it follows a re-estimated ``a``.  Given (``c=`` or ``damper.c =``): ``a + c``
        is the closed-damper flow (a VAV's minimum flow), ``c`` is
        estimable, the flow never goes negative and full opening still
        gives the nominal flow."""
        kw = dict(
            start_time=[datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)],
            end_time=[datetime.datetime(2023, 1, 1, 1, 40, 0, tzinfo=tz.UTC)],
            step_size=[600],
        )
        when = datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)

        def flow(damper, position):
            damper.initialize(**kw)
            damper.input["damperPosition"].set(torch.tensor([position]), i_t=0)
            damper.do_step(second_time=0, date_time=when, step_size=600, step_index=0)
            return damper.output["airFlowRate"].get().item()

        tied = DamperSystem(id="tied", a=1.0, nominalAirFlowRate=0.5)
        self.assertIsNone(tied.c)
        self.assertNotIn("c", [e[1] for e in tied.get_estimable_parameters()])
        self.assertAlmostEqual(flow(tied, 0.0), 0.0)
        tied.a = twin4build.utils.types.Parameter(torch.tensor(2.0), requires_grad=False, scaling="log")
        self.assertAlmostEqual(flow(tied, 0.0), 0.0)  # c followed a
        self.assertAlmostEqual(flow(tied, 1.0), 0.5, places=6)

        free = DamperSystem(id="free", a=1.0, nominalAirFlowRate=0.5, c=-0.9)
        self.assertIsNotNone(free.c)
        self.assertIn("c", [e[1] for e in free.get_estimable_parameters()])
        self.assertAlmostEqual(flow(free, 0.0), 0.1, places=6)   # minimum flow a + c
        self.assertAlmostEqual(flow(free, 1.0), 0.5, places=6)   # still the nominal flow

        untied = DamperSystem(id="untied", a=1.0, nominalAirFlowRate=0.5)
        untied.c = -1.2  # below -a: a dead band, never a negative flow
        self.assertIsNotNone(untied.c)
        self.assertAlmostEqual(flow(untied, 0.0), 0.0)
        self.assertAlmostEqual(flow(untied, 1.0), 0.5, places=6)

    def test_phi0_is_the_closed_flow_over_nominal(self):
        """Given ``phi0``, ``c = phi0 nominal - a``: the closed damper passes
        ``phi0`` times the nominal flow, full opening still gives the nominal
        flow, a re-estimated ``a`` keeps the closed flow, and a given ``c`` is
        not used.  Absent, nothing changes."""
        kw = dict(
            start_time=[datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)],
            end_time=[datetime.datetime(2023, 1, 1, 1, 40, 0, tzinfo=tz.UTC)],
            step_size=[600],
        )
        when = datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)

        def flow(damper, position):
            damper.initialize(**kw)
            damper.input["damperPosition"].set(torch.tensor([position]), i_t=0)
            damper.do_step(second_time=0, date_time=when, step_size=600, step_index=0)
            return damper.output["airFlowRate"].get().item()

        damper = DamperSystem(id="phi0", a=1.0, nominalAirFlowRate=0.5, phi0=0.2)
        self.assertIn("phi0", [e[1] for e in damper.get_estimable_parameters()])
        self.assertAlmostEqual(flow(damper, 0.0), 0.1, places=6)  # 0.2 x 0.5
        self.assertAlmostEqual(flow(damper, 1.0), 0.5, places=6)
        damper.a = twin4build.utils.types.Parameter(torch.tensor(2.5), requires_grad=False, scaling="log")
        self.assertAlmostEqual(flow(damper, 0.0), 0.1, places=6)  # the closed flow stays
        self.assertAlmostEqual(flow(damper, 1.0), 0.5, places=6)

        both = DamperSystem(id="both", a=1.0, nominalAirFlowRate=0.5, c=-0.9, phi0=0.4)
        self.assertAlmostEqual(flow(both, 0.0), 0.2, places=6)  # phi0 decides, c = 0.2 - 1

        plain = DamperSystem(id="plain", a=1.0, nominalAirFlowRate=0.5)
        self.assertIsNone(plain.phi0)
        self.assertNotIn("phi0", [e[1] for e in plain.get_estimable_parameters()])
        self.assertAlmostEqual(flow(plain, 0.0), 0.0)

    def test_phi0_gives_the_closed_flow_its_own_gradient(self):
        """The closed flow's gradient is ``nominal`` along ``phi0`` and nothing
        along ``a``: the pair no longer moves it as a difference."""
        a = torch.tensor(1.0, requires_grad=True)
        phi0 = torch.tensor(0.2, requires_grad=True)
        nominal = torch.tensor(0.5)
        damper = DamperSystem(id="grad", a=1.0, nominalAirFlowRate=0.5, phi0=0.2)
        c = damper.derive({"a": a, "phi0": phi0, "nominalAirFlowRate": nominal}, 600.0)["c"]
        closed = DamperSystem.characteristic(a, nominal, torch.tensor(0.0), c)
        g_a, g_phi0 = torch.autograd.grad(closed, (a, phi0))
        self.assertAlmostEqual(closed.item(), 0.1, places=6)
        self.assertAlmostEqual(g_phi0.item(), 0.5, places=6)
        self.assertAlmostEqual(g_a.item(), 0.0, places=6)

    def test_a_closed_flow_of_zero_still_feels_phi0(self):
        """At ``phi0 = 0`` the closed flow sits on the kink at zero flow; its
        gradient along ``phi0`` is the open side's, ``nominal``, on every torch
        version, so a fit started there can open the closed flow."""
        a = torch.tensor(1.0)
        phi0 = torch.tensor(0.0, requires_grad=True)
        nominal = torch.tensor(0.5)
        damper = DamperSystem(id="kink", a=1.0, nominalAirFlowRate=0.5, phi0=0.0)
        c = damper.derive({"a": a, "phi0": phi0, "nominalAirFlowRate": nominal}, 600.0)["c"]
        closed = DamperSystem.characteristic(a, nominal, torch.tensor(0.0), c)
        (g_phi0,) = torch.autograd.grad(closed, (phi0,))
        self.assertAlmostEqual(closed.item(), 0.0, places=6)
        self.assertAlmostEqual(g_phi0.item(), 0.5, places=6)

    def test_the_old_tie_raises_with_its_replacement(self):
        """``set_c`` and ``c_tied`` raise instead of doing nothing."""
        damper = DamperSystem(id="old_tie")
        with self.assertRaisesRegex(AttributeError, "damper.c = value"):
            damper.set_c(-0.9)
        with self.assertRaisesRegex(AttributeError, "c is optional"):
            damper.c_tied = False
        self.assertIsNone(damper.c)

    def test_do_step_batch(self):
        """Test damper system do_step method with batch size > 1."""
        damper_batch = DamperSystem(
            id="test_damper_batch", a=1.0, nominalAirFlowRate=0.5
        )

        batch_size = 3

        start_time = [datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)]
        end_time = [datetime.datetime(2023, 1, 1, 1, 40, 0, tzinfo=tz.UTC)]
        step_size = [600]
        damper_batch.initialize(
            start_time=start_time, end_time=end_time, step_size=step_size
        )
        damper_batch.input["damperPosition"].initialize(n_t=1, n_s=batch_size)
        damper_batch.output["damperPosition"].initialize(n_t=1, n_s=batch_size)
        damper_batch.output["airFlowRate"].initialize(n_t=1, n_s=batch_size)
        damper_batch.output["exhaustAirFlowRate"].initialize(n_t=1, n_s=batch_size)

        # Set input with batch size 3
        damper_batch.input["damperPosition"].set(torch.tensor([0.5, 0.7, 0.3]), i_t=0)

        # Execute a time step
        datetime_val = datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=tz.UTC)
        damper_batch.do_step(
            second_time=0, date_time=datetime_val, step_size=600, step_index=0
        )

        # Check that output was calculated - verify batch shape consistency
        airflow = damper_batch.output["airFlowRate"].get()
        self.assertIsNotNone(airflow)
        self.assertEqual(
            airflow.shape[0], batch_size
        )  # Output batch matches input batch


if __name__ == "__main__":
    unittest.main()
