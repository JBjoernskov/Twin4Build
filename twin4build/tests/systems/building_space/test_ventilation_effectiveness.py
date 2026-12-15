"""A room's ventilation effectiveness, one share for its CO2 and its heat balance.

In a measured building a room's CO2 can decay after occupancy, with the supply running, at well below the
perfect-mixing rate of its known volume; a fit without the share raises the volume instead.  ``mass.eps_vent`` is the
share of the supply that mixes with the room's air (the rest leaves by the extract at the supply's state): it scales
the supply stream's terms of the CO2 balance and, as the same share, of the heat balance.  At 1 the matrices are
bit-identical to those without it.  The extract then draws the room's air with the short-circuited supply mixed in.
"""
import datetime
import math
import os
import shutil
import unittest

import torch
from dateutil import tz

import twin4build as tb
import twin4build.utils.constants as constants
from twin4build.systems.building_space.building_space_mass_system import (
    MAKE_UP_CO2_SLOT,
    OUTDOOR_CO2_SLOT,
    SUPPLY_CO2_SLOT,
    BuildingSpaceMassSystem,
    mass_matrices,
)
from twin4build.systems.utils.discrete_statespace_system import bilinear_onestep


def _t(value):
    return torch.tensor([float(value)], dtype=torch.float64)


V, G_OCC, M_INF = 120.0, 5e-6, 0.004
KW = dict(make_up_co2_slot=MAKE_UP_CO2_SLOT, n_exchanges=0, supply_co2=True, infiltration_column=True)


class TestVentilationEffectiveness(unittest.TestCase):
    def test_at_one_the_matrices_are_bit_identical(self):
        without = mass_matrices(_t(V), _t(G_OCC), _t(M_INF), 1, **KW)
        at_one = mass_matrices(_t(V), _t(G_OCC), _t(M_INF), 1, eps_vent=_t(1.0), **KW)
        for a, b in zip(without, at_one):
            self.assertTrue(torch.equal(a, b))

    def test_it_scales_the_supply_stream_only(self):
        A, B, C, D, E, F = mass_matrices(_t(V), _t(G_OCC), _t(M_INF), 1, eps_vent=_t(0.4), **KW)
        A1, B1, C1, D1, E1, F1 = mass_matrices(_t(V), _t(G_OCC), _t(M_INF), 1, **KW)
        torch.testing.assert_close(E[0, 0], 0.4 * E1[0, 0], rtol=0, atol=1e-18)  # the supply displaces room air
        torch.testing.assert_close(F[0, 0, 0, SUPPLY_CO2_SLOT], 0.4 * F1[0, 0, 0, SUPPLY_CO2_SLOT], rtol=0, atol=1e-18)
        self.assertTrue(torch.equal(E[0, 1], E1[0, 1]))  # the make-up stream as before
        self.assertTrue(torch.equal(F[0, 1], F1[0, 1]))
        for a, b in ((A, A1), (B, B1), (C, C1), (D, D1)):  # infiltration, people, outdoor CO2 unchanged
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(float(F[0, 0, 0, OUTDOOR_CO2_SLOT]), 0.0)

    def test_the_excess_decays_at_eps_times_the_mixing_rate(self):
        """Supply only (no people, no infiltration, no make-up): the excess over the supply's CO2 decays as
        exp(-eps m_sup dt / (rho V)) per step (the step is exact)."""
        m_sup, dt, c0, c_sup = 0.05, 600.0, 1200.0, 420.0
        for eps in (1.0, 0.6, 0.25):
            A, B, C, D, E, F = mass_matrices(_t(V), _t(G_OCC), _t(1e-12), 1, eps_vent=_t(eps), **KW)
            n = B.shape[-1]
            u = torch.zeros((1, n), dtype=torch.float64)
            u[0, 0], u[0, OUTDOOR_CO2_SLOT], u[0, SUPPLY_CO2_SLOT] = m_sup, c_sup, c_sup
            x, _ = bilinear_onestep(A, B, C, D, E, F, torch.tensor([[c0]], dtype=torch.float64), u, dt)
            want = c_sup + (c0 - c_sup) * math.exp(-eps * m_sup * dt / (float(constants.RHO_AIR) * V))
            self.assertAlmostEqual(float(x[0, 0]), want, delta=1e-3)

    def test_the_room_estimates_it(self):
        self.assertIn("eps_vent", BuildingSpaceMassSystem.PARAM_NAMES)
        self.assertIn("mass.eps_vent", tb.BuildingSpaceSystem.PARAM_NAMES)
        room = BuildingSpaceMassSystem(id="r")
        built = room._build_matrices({"V": _t(V), "G_occ": _t(G_OCC), "m_inf": _t(M_INF), "eps_vent": _t(0.5)})
        plain = room._build_matrices({"V": _t(V), "G_occ": _t(G_OCC), "m_inf": _t(M_INF)})
        torch.testing.assert_close(built[4][0, 0], 0.5 * plain[4][0, 0], rtol=0, atol=1e-18)


START = datetime.datetime(2024, 1, 8, tzinfo=tz.UTC)
M_FLOW, T_SUPPLY = 0.05, 14.0


def _schedule(id_, value):
    return tb.ScheduleSystem(weekday_ruleset={"ruleset_default_value": value}, id=id_)


def _build_thermal(eps, model_id, fuse=True):
    """Two thermal zones coupled by a wall, each with a balanced supply and extract of ``M_FLOW`` at ``T_SUPPLY``,
    a heater in ``Zone``; both zones at ventilation effectiveness ``eps``."""
    model = tb.Model(id=model_id)
    zones = [
        tb.BuildingSpaceThermalSystem(C_air=1e6, C_wall=5e6, R_out=0.01, R_in=0.01, f_wall=0.0, f_air=0.0,
                                      Q_occ_gain=100.0, eps_vent=eps, id=id_)
        for id_ in ("Zone", "Other")
    ]
    flow, supply_t = _schedule("Flow", M_FLOW), _schedule("SupplyT", T_SUPPLY)
    outdoor, zero = _schedule("Outdoor", 5.0), _schedule("Zero", 0.0)
    for z in zones:
        model.add_connection(outdoor, z, "scheduleValue", "outdoorTemperature")
        model.add_connection(flow, z, "scheduleValue", "supplyAirFlowRate")
        model.add_connection(flow, z, "scheduleValue", "exhaustAirFlowRate")
        model.add_connection(supply_t, z, "scheduleValue", "supplyAirTemperature")
        model.add_connection(zero, z, "scheduleValue", "globalIrradiation")
        model.add_connection(zero, z, "scheduleValue", "numberOfPeople")
    model.add_connection(_schedule("Heater", 3000.0), zones[0], "scheduleValue", "heatGain")
    model.add_connection(zero, zones[1], "scheduleValue", "heatGain")
    wall = tb.WallSystem(C=2e5, R_a=0.02, R_b=0.02, id="Wall")
    model.add_connection(zones[0], wall, "indoorTemperature", "temperatureA")
    model.add_connection(zones[1], wall, "indoorTemperature", "temperatureB")
    model.add_connection(wall, zones[0], "heatFlowRateA", "wallHeatGain", input_port_index=0)
    model.add_connection(wall, zones[1], "heatFlowRateB", "wallHeatGain", input_port_index=0)
    model.load(draw_semantic_model=False, draw_simulation_model=False, enable_fusion=fuse)
    return model


def _build_room(eps, model_id):
    """One composite room (thermal and CO2) with a balanced supply and extract; ``mass.eps_vent = eps``."""
    model = tb.Model(id=model_id)
    room = tb.BuildingSpaceSystem(
        id="Zone",
        thermal=dict(C_wall=1e6, C_air=1e5, R_out=0.01, R_in=0.02, f_wall=0.5, f_air=0.3, Q_occ_gain=100.0),
        mass=dict(V=100.0, eps_vent=eps),
    )
    for port, value in (("outdoorTemperature", 5.0), ("numberOfPeople", 2.0), ("globalIrradiation", 0.0),
                        ("supplyAirFlowRate", M_FLOW), ("exhaustAirFlowRate", M_FLOW),
                        ("supplyAirTemperature", T_SUPPLY), ("heatGain", 3000.0)):
        model.add_connection(_schedule(f"s_{port}", value), room, "scheduleValue", port)
    model.load(draw_semantic_model=False, draw_simulation_model=False)
    return model


def _run(model, hours=6, step=600):
    tb.Simulator(model).simulate(
        start_time=START, end_time=START + datetime.timedelta(hours=hours), step_size=step, show_progress_bar=False
    )
    zone = model.components["Zone"]
    return (zone.output["indoorTemperature"].history().detach().flatten().clone(),
            zone.output["exhaustAirTemperature"].history().detach().flatten().clone())


class TestVentilationEffectivenessHeat(unittest.TestCase):
    """The same share in the heat balance, and the temperature of the air the extract draws."""

    def setUp(self):
        self.ids = []

    def tearDown(self):
        for model_id in self.ids:
            shutil.rmtree(os.path.join("generated_files", "models", model_id), ignore_errors=True)

    def _id(self, name):
        self.ids.append(f"test_eps_vent_{name}")
        return self.ids[-1]

    def test_the_extract_draws_the_short_circuited_supply(self):
        """Balanced flows at eps: the extract is (1 - eps) supply air and eps room air; at 1 it is the room's air.
        Fused, the block hands the derived output its parameter (``SS_DERIVED_PARAM_NAMES``)."""
        for fuse in (True, False):
            for eps in (1.0, 0.5):
                with self.subTest(fuse=fuse, eps=eps):
                    model = _build_thermal(eps, self._id(f"extract_{int(100 * eps)}_{fuse}"), fuse=fuse)
                    self.assertEqual(len(model._simulation_model._fused_components), int(fuse))  # zones and wall
                    t_room, t_exh = _run(model)
                    want = t_room + (1.0 - eps) * (T_SUPPLY - t_room)
                    torch.testing.assert_close(t_exh, want, rtol=0, atol=1e-9)

    def test_less_of_the_cool_supply_mixes_in(self):
        """A heated room ventilated with cooler air ends warmer when less of the supply mixes with it, fused or not."""
        for fuse in (True, False):
            with self.subTest(fuse=fuse):
                full, _ = _run(_build_thermal(1.0, self._id(f"full_{fuse}"), fuse=fuse))
                half, _ = _run(_build_thermal(0.5, self._id(f"half_{fuse}"), fuse=fuse))
                self.assertGreater(float(half[-1] - full[-1]), 0.5)

    def test_the_room_uses_one_share_for_heat_and_co2(self):
        """In the composite room the thermal side reads ``mass.eps_vent``."""
        self.assertEqual(tb.BuildingSpaceSystem.SHARED_UNIT_PARAMS["thermal.eps_vent"], "mass.eps_vent")
        full, _ = _run(_build_room(1.0, self._id("room_full")))
        t_room, t_exh = _run(_build_room(0.5, self._id("room_half")))
        self.assertGreater(float(t_room[-1] - full[-1]), 0.5)  # the heat balance took the CO2 model's share
        torch.testing.assert_close(t_exh, t_room + 0.5 * (T_SUPPLY - t_room), rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
