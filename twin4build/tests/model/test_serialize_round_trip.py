"""``Model.serialize()`` -> ``Model.load(filename=...)`` must give the model back.

Regressions covered:

* nested parameters (``thermal.C_wall``, ``mass.V``) are serialized as
  dotted literals that no constructor accepts, and used to reload at their
  class defaults;
* ``SpaceHeaterSystem`` had no ``UA`` constructor argument, so a fitted UA
  reloaded as the placeholder (and ``initialize`` then re-solved it);
* a sensor's unit transformation is a callable, not a literal, and was
  dropped -- a saved calibrated model replayed in raw units (#190).  It now
  travels as an import path (``module:qualname``);
* a model that was loaded from a file serialized the triples of that file
  next to its own (every connection twice, JSON literals as Python reprs),
  to a file that did not load again.
"""

# Standard library imports
import datetime
import os
import shutil
import tempfile
import unittest

# Third party imports
import pandas as pd
import torch
from dateutil import tz
from rdflib import RDF, Graph

# Local application imports
import twin4build as tb
import twin4build.core as core
from twin4build.systems.building_space.building_space_system import BuildingSpaceSystem
from twin4build.systems.schedule.schedule_system import ScheduleSystem
from twin4build.systems.sensor.sensor_system import SensorSystem
from twin4build.systems.space_heater.space_heater_system import SpaceHeaterSystem
from twin4build.utils.data_loaders.sources import CsvSource

tb._IS_TESTING = True


def clip_irradiance(x):
    """A second module-level transformation, for the irradiation feed."""
    return min(max(float(x), 0.0), 1500.0)


def celsius_from_deci(x):
    """A module-level transformation: importable by name."""
    return x / 10.0


def _schedule(id_, value):
    return ScheduleSystem(
        id=id_,
        weekday_ruleset={
            "ruleset_start_minute": [], "ruleset_end_minute": [], "ruleset_start_hour": [],
            "ruleset_end_hour": [], "ruleset_value": [], "ruleset_default_value": value,
        },
    )


class TestSerializeRoundTrip(unittest.TestCase):
    MODEL_ID = "test_serialize_round_trip"
    START = datetime.datetime(2023, 1, 1, tzinfo=tz.UTC)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        index = pd.date_range(cls.START, periods=13, freq="10min", tz="UTC")
        pd.DataFrame({"time": index, "value": [50.0 + i for i in range(13)]}).to_csv(
            os.path.join(cls.tmp, "outdoor.csv"), index=False
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        for mid in (cls.MODEL_ID, cls.MODEL_ID + "_reloaded"):
            path = os.path.join("generated_files", "models", mid)
            if os.path.exists(path):
                shutil.rmtree(path, ignore_errors=True)

    def _build(self):
        model = tb.Model(id=self.MODEL_ID)
        room = BuildingSpaceSystem(
            id="room",
            thermal=dict(C_wall=1e6, C_air=1e4, R_out=0.01, R_in=0.02, f_wall=0.5, f_air=0.3, Q_occ_gain=100.0),
            mass=dict(V=100.0),
        )
        heater = SpaceHeaterSystem(id="heater")
        outdoor = SensorSystem(
            id="outdoor_sensor",
            source=CsvSource(os.path.join(self.tmp, "outdoor.csv"), date_column=0, value_column=1),
            transformation=celsius_from_deci,
        )
        model.add_connection(outdoor, room, "measuredValue", "outdoorTemperature")
        model.add_connection(_schedule("people", 0.0), room, "scheduleValue", "numberOfPeople")
        model.add_connection(_schedule("sun", 0.0), room, "scheduleValue", "globalIrradiation")
        model.add_connection(_schedule("flow", 0.05), room, "scheduleValue", "supplyAirFlowRate")
        model.add_connection(_schedule("t_sup", 18.0), room, "scheduleValue", "supplyAirTemperature")
        model.add_connection(_schedule("water", 0.01), heater, "scheduleValue", "waterFlowRate")
        model.add_connection(_schedule("t_water", 60.0), heater, "scheduleValue", "supplyWaterTemperature")
        model.add_connection(room, heater, "indoorTemperature", "indoorTemperature")
        model.add_connection(heater, room, "toRoomPower", "heatGain")
        model.load()
        # "Fitted" values, nested and flat, written the way the estimator writes them.
        model.simulation_model._write_parameters(
            [4.2e6, 150.0, 37.5, 2.5e5],
            [room, room, heater, heater],
            ["thermal.C_wall", "mass.V", "UA", "thermalMassHeatCapacity"],
            overwrite=True,
        )
        return model, room, heater, outdoor

    def _simulate(self, model):
        sim = tb.Simulator(model, execution_mode="object")
        sim.simulate(
            start_time=self.START, end_time=self.START + datetime.timedelta(hours=2),
            step_size=600, show_progress_bar=False,
        )
        return model.components["room"].output["indoorTemperature"]._history.detach().clone()

    def test_values_transformation_and_simulation_survive(self):
        model, room, heater, outdoor = self._build()
        reference = self._simulate(model)
        model.serialize()
        path, _ = model._simulation_model._semantic_model.get_dir(filename="instance_graph.ttl")

        reloaded = tb.Model(id=self.MODEL_ID + "_reloaded")
        reloaded.load(filename=path)
        self.assertEqual(set(reloaded.components), set(model.components))
        room2, heater2, outdoor2 = (reloaded.components[k] for k in ("room", "heater", "outdoor_sensor"))
        self.assertAlmostEqual(float(room2.thermal.C_wall.get().reshape(-1)[0]), 4.2e6, delta=1.0)
        self.assertAlmostEqual(float(room2.mass.V.get().reshape(-1)[0]), 150.0, places=6)
        self.assertAlmostEqual(float(heater2.UA.get().reshape(-1)[0]), 37.5, places=6)
        self.assertAlmostEqual(float(heater2.thermalMassHeatCapacity.get().reshape(-1)[0]), 2.5e5, delta=1e-3)
        self.assertIs(outdoor2.transformation, celsius_from_deci)

        torch.testing.assert_close(self._simulate(reloaded), reference)

    def test_sized_bounds_survive(self):
        """19 Nov 2026: a size quantity sized by the translation (``System.size_parameter``: bounds relative to its
        size) reloaded with its class's absolute bounds -- the size was not saved, only the value. Every stage that
        loads a saved model then fitted e.g. a room's volume within 10-1000 m3 instead of 0.5-2 x its own. The size
        is the anchor: the fitted value moves, the bounds stay relative to the size."""
        model, room, heater, outdoor = self._build()
        heater.size_parameter("UA", 30.0)
        room.size_parameter("mass.V", 120.0)
        # the fit moves the values, not the bounds
        model.simulation_model._write_parameters([37.5, 150.0], [heater, room], ["UA", "mass.V"], overwrite=True)
        ua_lo, ua_hi = heater.parameter["UA"]["relative"]
        v_lo, v_hi = room.mass.parameter["V"]["relative"]
        model.serialize()
        path, _ = model._simulation_model._semantic_model.get_dir(filename="instance_graph.ttl")
        model_id = self.MODEL_ID + "_sized"
        try:
            reloaded = tb.Model(id=model_id)
            reloaded.load(filename=path)
            heater2, room2 = reloaded.components["heater"], reloaded.components["room"]
            self.assertAlmostEqual(float(heater2.UA.get().reshape(-1)[0]), 37.5, places=6)
            self.assertAlmostEqual(float(room2.mass.V.get().reshape(-1)[0]), 150.0, places=6)
            for owner, leaf, size, lo, hi in ((heater2, "UA", 30.0, ua_lo, ua_hi), (room2.mass, "V", 120.0, v_lo, v_hi)):
                entry = owner.parameter[leaf]
                self.assertTrue(entry.get("sized"), leaf)
                self.assertAlmostEqual(float(entry["lb"]), lo * size, places=6)
                self.assertAlmostEqual(float(entry["ub"]), hi * size, places=6)
            bounds = {path: (lb, ub) for _, path, _, lb, ub in heater2.get_estimable_parameters()}
            self.assertAlmostEqual(bounds["UA"][0], ua_lo * 30.0, places=6)
            # and once more through the reloaded model's own files
            reloaded.serialize()
            path2, _ = reloaded._simulation_model._semantic_model.get_dir(filename="instance_graph.ttl")
            third = tb.Model(id=model_id + "_again")
            third.load(filename=path2)
            self.assertAlmostEqual(float(third.components["room"].mass.parameter["V"]["ub"]), v_hi * 120.0, places=6)
        finally:
            for mid in (model_id, model_id + "_again"):
                shutil.rmtree(os.path.join("generated_files", "models", mid), ignore_errors=True)

    def test_reloaded_model_serializes_to_a_file_that_loads(self):
        model, room, heater, outdoor = self._build()
        reference = self._simulate(model)
        model.serialize()
        path, _ = model._simulation_model._semantic_model.get_dir(filename="instance_graph.ttl")
        connections = lambda m: sorted(
            (c.id, connection.output_port, point.connection_point_of.id, point.input_port)
            for c in m.components.values()
            for connection in c.connected_through
            for point in connection.connects_system_at
        )
        ids = [self.MODEL_ID + "_second", self.MODEL_ID + "_third"]
        try:
            for model_id in ids:
                reloaded = tb.Model(id=model_id)
                reloaded.load(filename=path)
                self.assertEqual(set(reloaded.components), set(model.components))
                self.assertEqual(connections(reloaded), connections(model))
                reloaded.serialize()
                path, _ = reloaded._simulation_model._semantic_model.get_dir(filename="instance_graph.ttl")
                graph = Graph()
                graph.parse(path, format="turtle")
                for kind, expected in (
                    (core.namespace.S4SYST.Connection, sum(len(c.connected_through) for c in model.components.values())),
                    (core.namespace.S4SYST.ConnectionPoint, sum(len(c.connects_at) for c in model.components.values())),
                ):
                    self.assertEqual(len(set(graph.subjects(RDF.type, kind))), expected)
            torch.testing.assert_close(self._simulate(reloaded), reference)
        finally:
            for model_id in ids:
                shutil.rmtree(os.path.join("generated_files", "models", model_id), ignore_errors=True)

    def test_outdoor_environment_feed_transformations_survive(self):
        from twin4build.systems.outdoor_environment.outdoor_environment_system import (
            OutdoorEnvironmentSystem,
        )

        model = tb.Model(id=self.MODEL_ID + "_outdoor")

        outdoor = OutdoorEnvironmentSystem(
            id="outdoor",
            outdoorTemperature_source=CsvSource(os.path.join(self.tmp, "outdoor.csv")),
            globalIrradiation_source=CsvSource(os.path.join(self.tmp, "outdoor.csv")),
        )
        outdoor.set_transformation(celsius_from_deci)
        outdoor.globalIrradiation_transformation = clip_irradiance
        sink = _schedule("sink", 0.0)
        room = BuildingSpaceSystem(id="room2", mass=dict(V=100.0))
        model.add_connection(outdoor, room, "outdoorTemperature", "outdoorTemperature")
        model.add_connection(outdoor, room, "globalIrradiation", "globalIrradiation")
        for port, value in (("numberOfPeople", 0.0), ("supplyAirFlowRate", 0.0), ("supplyAirTemperature", 18.0), ("heatGain", 0.0)):
            model.add_connection(_schedule(f"s_{port}", value), room, "scheduleValue", port)
        del sink
        model.load()
        saved = outdoor.populate_config()["parameters"]
        self.assertEqual(saved["outdoorTemperature_transformation"], f"{__name__}:celsius_from_deci")
        self.assertEqual(saved["globalIrradiation_transformation"], f"{__name__}:clip_irradiance")
        model.serialize()
        path, _ = model._simulation_model._semantic_model.get_dir(filename="instance_graph.ttl")
        try:
            reloaded = tb.Model(id=self.MODEL_ID + "_outdoor_reloaded")
            reloaded.load(filename=path)
            outdoor2 = reloaded.components["outdoor"]
            self.assertIs(outdoor2.outdoorTemperature_transformation, celsius_from_deci)
            self.assertIs(outdoor2.globalIrradiation_transformation, clip_irradiance)
        finally:
            for mid in (self.MODEL_ID + "_outdoor", self.MODEL_ID + "_outdoor_reloaded"):
                shutil.rmtree(os.path.join("generated_files", "models", mid), ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
