"""A room takes several space heaters (19 Nov 2026): ``heatGain`` has a slot per heater, all of it into the air.

A room whose emitters sit on two heating circuits has a heater per circuit; until then the port took one heater.  Two
heaters must heat the room exactly as one heater giving their sum, fused with the room's walls or not, in the thermal
room and in the composite room; a room with no heater has no heater slot and behaves as one heated by nothing.
"""

import datetime
import os
import shutil
import unittest

import torch
from dateutil import tz

import twin4build as tb

tb._IS_TESTING = True
START = datetime.datetime(2024, 1, 8, tzinfo=tz.UTC)


def _schedule(id_, value):
    return tb.ScheduleSystem(weekday_ruleset={"ruleset_default_value": value}, id=id_)


def _zone(id_):
    return tb.BuildingSpaceThermalSystem(
        C_air=1e6, C_wall=5e6, R_out=0.01, R_in=0.01, f_wall=0.0, f_air=0.0, Q_occ_gain=100.0, id=id_
    )


def build_thermal(heats, model_id, fuse=True):
    """Two thermal zones coupled by a wall (so the zones fuse with it); ``Zone`` heated by a schedule per entry of
    ``heats`` [W]."""
    model = tb.Model(id=model_id)
    zone, other = _zone("Zone"), _zone("Other")
    outdoor, zero, supply_t = _schedule("Outdoor", 5.0), _schedule("Zero", 0.0), _schedule("SupplyT", 20.0)
    for z in (zone, other):
        model.add_connection(outdoor, z, "scheduleValue", "outdoorTemperature")
        model.add_connection(zero, z, "scheduleValue", "supplyAirFlowRate")
        model.add_connection(zero, z, "scheduleValue", "exhaustAirFlowRate")
        model.add_connection(supply_t, z, "scheduleValue", "supplyAirTemperature")
        model.add_connection(zero, z, "scheduleValue", "globalIrradiation")
        model.add_connection(zero, z, "scheduleValue", "numberOfPeople")
    for k, q in enumerate(heats):
        model.add_connection(_schedule(f"Heater{k}", q), zone, "scheduleValue", "heatGain", input_port_index=k)
    model.add_connection(zero, other, "scheduleValue", "heatGain")
    wall = tb.WallSystem(C=2e5, R_a=0.02, R_b=0.02, id="Wall")
    model.add_connection(zone, wall, "indoorTemperature", "temperatureA")
    model.add_connection(other, wall, "indoorTemperature", "temperatureB")
    model.add_connection(wall, zone, "heatFlowRateA", "wallHeatGain", input_port_index=0)
    model.add_connection(wall, other, "heatFlowRateB", "wallHeatGain", input_port_index=0)
    model.load(draw_semantic_model=False, draw_simulation_model=False, enable_fusion=fuse)
    return model


def build_composite(heats, model_id):
    """One composite room (thermal and CO2) heated by a schedule per entry of ``heats`` [W]."""
    model = tb.Model(id=model_id)
    room = tb.BuildingSpaceSystem(
        id="Zone",
        thermal=dict(C_wall=1e6, C_air=1e5, R_out=0.01, R_in=0.02, f_wall=0.5, f_air=0.3, Q_occ_gain=100.0),
        mass=dict(V=100.0),
    )
    for port, value in (("outdoorTemperature", 5.0), ("numberOfPeople", 2.0), ("globalIrradiation", 0.0),
                        ("supplyAirFlowRate", 0.05), ("supplyAirTemperature", 18.0)):
        model.add_connection(_schedule(f"s_{port}", value), room, "scheduleValue", port)
    for k, q in enumerate(heats):
        model.add_connection(_schedule(f"Heater{k}", q), room, "scheduleValue", "heatGain", input_port_index=k)
    model.load(draw_semantic_model=False, draw_simulation_model=False)
    return model


def simulate(model, hours=6, step=600):
    tb.Simulator(model).simulate(
        start_time=START, end_time=START + datetime.timedelta(hours=hours), step_size=step, show_progress_bar=False
    )
    return model.components["Zone"].output["indoorTemperature"].history().detach().flatten().clone()


class TestHeatGainSlots(unittest.TestCase):
    def setUp(self):
        self.ids = []

    def tearDown(self):
        for model_id in self.ids:
            shutil.rmtree(os.path.join("generated_files", "models", model_id), ignore_errors=True)

    def _id(self, name):
        self.ids.append(f"test_heat_slots_{name}")
        return self.ids[-1]

    def test_two_heaters_heat_the_room_as_their_sum(self):
        for fuse in (True, False):
            with self.subTest(fuse=fuse):
                two = build_thermal([900.0, 600.0], self._id(f"two_{fuse}"), fuse=fuse)
                one = build_thermal([1500.0], self._id(f"one_{fuse}"), fuse=fuse)
                t_two, t_one = simulate(two), simulate(one)
                self.assertGreater(float(t_one[-1] - t_one[0]), 0.1)  # the heat shows
                torch.testing.assert_close(t_two, t_one, rtol=0, atol=1e-9)

    def test_the_layout_has_a_slot_per_heater(self):
        two = build_thermal([900.0, 600.0], self._id("layout_two"))
        one = build_thermal([1500.0], self._id("layout_one"))
        for model, n in ((two, 2), (one, 1)):
            zone = model.components["Zone"]
            self.assertEqual(zone.n_heaters, n)
            self.assertIn(("heatGain", n), zone._ss_layout()["u"])
            self.assertEqual(zone.MAKE_UP_TEMPERATURE_SLOT, 6 + n)
            names = [port for port, width in zone._ss_layout()["u"] for _ in range(width)]
            self.assertEqual(names[zone.MAKE_UP_TEMPERATURE_SLOT], "makeUpAirTemperature")

    def test_a_room_without_a_heater_is_heated_by_nothing(self):
        # it keeps the one heat slot a room always had (the layout of a room stepped on its own), reading 0
        none = build_thermal([], self._id("none"))
        zero = build_thermal([0.0], self._id("zero"))
        self.assertEqual(none.components["Zone"].n_heaters, 1)
        self.assertIn(("heatGain", 1), none.components["Zone"]._ss_layout()["u"])
        self.assertEqual(none.components["Zone"].MAKE_UP_TEMPERATURE_SLOT, 7)
        torch.testing.assert_close(simulate(none), simulate(zero), rtol=0, atol=1e-9)

    def test_the_composite_room_takes_two_heaters(self):
        two = build_composite([900.0, 600.0], self._id("composite_two"))
        one = build_composite([1500.0], self._id("composite_one"))
        t_two, t_one = simulate(two), simulate(one)
        self.assertGreater(float(t_one[-1] - t_one[0]), 0.1)
        torch.testing.assert_close(t_two, t_one, rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
