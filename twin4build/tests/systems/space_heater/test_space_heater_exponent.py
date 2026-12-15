"""The emitter exponent ``n`` of ``SpaceHeaterSystem``.

A rated radiator gives a heat output ``Q ~ theta^n`` in its excess
temperature ``theta`` over the room.  With ``n`` other than 1 each element's
conductance to the room is ``UA/n_el * (theta_i / theta_ref)^(n - 1)``,
``theta_i = max(T_i - T_zone, theta_min)`` at the start of the step, held
over the step.  The factor depends on the state, so such a radiator is not
fused with its room.

Covered:

1. ``n`` = 1 is the linear step bit for bit, the settings add nothing to the
   parameters ``forward`` reads, and the radiator still fuses;
2. ``n`` = 1.3: the step for known excesses at its start, by hand without
   water flow (each element decays alone) and against an independently built
   exact ZOH step with water flow;
3. ``n`` other than 1 is no end of a fusable arc; a model with it runs in the
   functional engine as in object mode, with a finite and correct gradient
   with respect to ``UA``; a radiator fused before its ``n`` changed refuses
   to run;
4. batched copies: equal ``n`` share a copy, different ``n`` batch apart, and
   every copy gives its own outputs;
5. ``serialize`` and ``load`` keep ``n``, ``theta_ref`` and ``theta_min``,
   and ``check_system`` passes with ``n`` = 1.3;
6. the settings are checked, and ``fusable`` reads False while ``n`` is not 1.
"""

# Standard library imports
import datetime
import math
import os
import shutil
import unittest

# Third party imports
import torch
from dateutil import tz

# Local application imports
import twin4build as tb
from twin4build.model.partition import Edge, _is_fusable
from twin4build.systems.utils.discrete_statespace_system import bilinear_onestep
from twin4build.testing import check_system
from twin4build.utils import constants

tb._IS_TESTING = True

START = datetime.datetime(2024, 1, 4, tzinfo=tz.UTC)
CP = float(constants.CP_WATER)
FLOW = 0.02  # kg/s
T_SUPPLY = 60.0
STEP = 600.0
MODEL_IDS = []


def _schedule(value, sid):
    return tb.ScheduleSystem(
        weekday_ruleset={
            "ruleset_default_value": value,
            "ruleset_start_minute": [],
            "ruleset_end_minute": [],
            "ruleset_start_hour": [],
            "ruleset_end_hour": [],
            "ruleset_value": [],
        },
        id=sid,
    )


def _window(base, value, start_hour, end_hour, sid):
    """``value`` from ``start_hour`` to ``end_hour``, ``base`` otherwise."""
    return tb.ScheduleSystem(
        weekday_ruleset={
            "ruleset_default_value": base,
            "ruleset_start_minute": [0],
            "ruleset_end_minute": [0],
            "ruleset_start_hour": [start_hour],
            "ruleset_end_hour": [end_hour],
            "ruleset_value": [value],
        },
        id=sid,
    )


def _zone(sid):
    return tb.BuildingSpaceThermalSystem(
        C_air=1e6, C_wall=5e6, R_out=0.01, R_in=0.01, f_wall=0.0, f_air=0.0, Q_occ_gain=100.0, id=sid
    )


def _rooms(exponents, fuse=True, model_id="exponent_rooms", **heater_kwargs):
    """A zone with a radiator for each entry of ``exponents`` (the
    radiators' ``n``; different UA and heat capacities); the valves open at
    hour 1."""
    MODEL_IDS.append(model_id)
    model = tb.Model(id=model_id)
    outdoor, zero, supply_air = _schedule(5.0, "Outdoor"), _schedule(0.0, "Zero"), _schedule(20.0, "SupplyAirTemp")
    water = _schedule(T_SUPPLY, "WaterTemp")
    flow = _window(0.0, FLOW, 1, 23, "WaterFlow")
    for k, n in enumerate(exponents):
        zone = _zone(f"Zone{k}")
        for port, src in (
            ("outdoorTemperature", outdoor), ("supplyAirFlowRate", zero), ("exhaustAirFlowRate", zero),
            ("supplyAirTemperature", supply_air), ("globalIrradiation", zero), ("numberOfPeople", zero),
        ):
            model.add_connection(src, zone, "scheduleValue", port)
        kwargs = dict(heater_kwargs)
        if n is not None:
            kwargs["n"] = n
        radiator = tb.SpaceHeaterSystem(
            thermalMassHeatCapacity=2e5 * (1 + 0.5 * k), UA=50.0 + 15.0 * k, nelements=3, id=f"Radiator{k}", **kwargs
        )
        model.add_connection(water, radiator, "scheduleValue", "supplyWaterTemperature")
        model.add_connection(flow, radiator, "scheduleValue", "waterFlowRate")
        model.add_connection(zone, radiator, "indoorTemperature", "indoorTemperature")
        model.add_connection(radiator, zone, "toRoomPower", "heatGain")
    model.load(draw_semantic_model=False, draw_simulation_model=False, enable_fusion=fuse)
    return model


def _simulate(model, hours=4, step=int(STEP), **kwargs):
    sim = tb.Simulator(model, **kwargs)
    sim.simulate(
        start_time=START,
        end_time=START + datetime.timedelta(hours=hours),
        step_size=step,
        show_progress_bar=False,
    )
    return sim


def _series(port, i_c=0):
    hist = port.history()
    return hist.reshape(hist.shape[0], -1)[:, i_c].detach().cpu().clone()


def _instance_series(model, cid, port, batched=False):
    if not batched:
        return _series(model.components[cid].output[port])
    meta, i_c = model._component_to_meta[cid]
    return _series(meta.output[port], i_c)


def _step(heater, x, t_zone, flow, t_supply=T_SUPPLY, ua=60.0, capacity=3e5):
    """One ``forward`` of ``heater`` from the element temperatures ``x``
    (copies x elements), with the parameters ``ua`` and ``capacity`` (one per
    copy)."""
    dt = torch.float64
    n_c = x.shape[0]
    p = {
        "thermalMassHeatCapacity": torch.as_tensor(capacity, dtype=dt).reshape(-1).expand(n_c).clone(),
        "UA": torch.as_tensor(ua, dtype=dt).reshape(-1).expand(n_c).clone(),
    }
    inputs = {
        "supplyWaterTemperature": torch.full((n_c,), t_supply, dtype=dt),
        "waterFlowRate": torch.as_tensor(flow, dtype=dt).reshape(-1).expand(n_c).clone(),
        "indoorTemperature": torch.as_tensor(t_zone, dtype=dt).reshape(-1).expand(n_c).clone(),
    }
    params = heater.full_params(p, STEP)
    x_next, outputs = heater.forward(x, inputs, params, STEP)
    return p, inputs, params, x_next, outputs


def _zoh_by_hand(x, t_zone, flow, n, ua=60.0, capacity=3e5, theta_ref=20.0, theta_min=0.5):
    """The exponent law's step for one radiator, built independently: the
    element equations ``C_el dT_i/dt = m c_p (T_{i-1} - T_i) - UA_i (T_i -
    T_zone)`` (``T_0`` the supply temperature) with ``UA_i`` at the start of
    the step, discretised exactly with one matrix exponential."""
    dt = torch.float64
    n_el = x.numel()
    c_el = capacity / n_el
    theta = [max(float(x[i]) - t_zone, theta_min) for i in range(n_el)]
    ua_i = [ua / n_el * (theta[i] / theta_ref) ** (n - 1.0) for i in range(n_el)]
    M = torch.zeros(n_el + 1, n_el + 1, dtype=dt)
    for i in range(n_el):
        M[i, i] = -(flow * CP + ua_i[i]) / c_el
        if i > 0:
            M[i, i - 1] = flow * CP / c_el
        M[i, n_el] = ua_i[i] * t_zone / c_el + (flow * CP * T_SUPPLY / c_el if i == 0 else 0.0)
    step = torch.linalg.matrix_exp(M * STEP)
    x_next = step[:n_el, :n_el] @ x.to(dt) + step[:n_el, n_el]
    to_room = sum(ua_i[i] * (float(x_next[i]) - t_zone) for i in range(n_el))
    return x_next, to_room


def tearDownModule():
    for model_id in MODEL_IDS + [m + "_reloaded" for m in MODEL_IDS]:
        shutil.rmtree(os.path.join("generated_files", "models", model_id), ignore_errors=True)


class TestLinearIsUnchanged(unittest.TestCase):
    def test_n_one_is_the_linear_step_bit_for_bit(self):
        """``n`` = 1 (the default) runs the linear step as it is: the same
        tensors as one step of the class's linear matrices."""
        for kwargs in ({}, {"n": 1.0}, {"n": 1, "theta_ref": 7.0, "theta_min": 3.0}):
            with self.subTest(**kwargs):
                heater = tb.SpaceHeaterSystem(thermalMassHeatCapacity=3e5, UA=60.0, nelements=3, id="Rad", **kwargs)
                x = torch.tensor([[48.0, 35.0, 22.5], [30.0, 26.0, 21.1]], dtype=torch.float64)
                p, inputs, _, x_next, outputs = _step(heater, x, [21.0, 20.0], [FLOW, 0.0], ua=[60.0, 45.0])
                u = torch.stack(
                    [inputs["supplyWaterTemperature"], inputs["waterFlowRate"], inputs["indoorTemperature"]], dim=-1
                )
                x_ref, y_ref = bilinear_onestep(*heater._build_matrices(p), x, u, STEP)
                self.assertTrue(torch.equal(x_next, x_ref))
                self.assertTrue(torch.equal(outputs["outletWaterTemperature"], y_ref[..., 0]))
                self.assertTrue(torch.equal(outputs["toRoomPower"], y_ref[..., 1]))
                self.assertTrue(
                    torch.equal(
                        outputs["toRadiatorPower"],
                        inputs["waterFlowRate"] * CP * (inputs["supplyWaterTemperature"] - y_ref[..., 0]),
                    )
                )

    def test_the_settings_add_no_parameter_to_the_step(self):
        """``n``, ``theta_ref`` and ``theta_min`` are structural: read from the
        System, never from the parameters ``forward`` is given."""
        self.assertEqual(
            tb.SpaceHeaterSystem.value_settings(),
            ("Q_flow_nominal_sh", "T_a_nominal_sh", "T_b_nominal_sh", "TAir_nominal_sh"),
        )

    def test_n_one_still_fuses_and_runs_as_the_default(self):
        default = _rooms([None], model_id="exponent_default")
        explicit = _rooms([1.0], model_id="exponent_one")
        for model in (default, explicit):
            self.assertEqual(len(model.simulation_model._fused_components), 1)
            self.assertIs(model.components["Radiator0"].fusable, True)
            _simulate(model)
        for cid, port in (
            ("Zone0", "indoorTemperature"), ("Radiator0", "toRoomPower"), ("Radiator0", "toRadiatorPower"),
        ):
            a, b = _instance_series(default, cid, port), _instance_series(explicit, cid, port)
            self.assertGreater(float(a.abs().max()), 1.0)
            self.assertTrue(torch.equal(a, b), f"{cid}.{port}")


class TestTheLaw(unittest.TestCase):
    def test_room_power_for_known_excesses_without_flow(self):
        """No water flow: element ``i`` decays alone with its conductance
        ``UA_i = UA/3 * (theta_i / 20)^0.3``, ``theta_i = max(T_i - T_zone,
        0.5)`` at the start of the step, so after the step its excess is
        ``(T_i - T_zone) exp(-UA_i dt / C_i)`` and the room power is the sum
        of ``UA_i`` times those.  The last element starts 0.2 K above the room,
        below theta_min: its conductance is taken at 0.5 K."""
        heater = tb.SpaceHeaterSystem(thermalMassHeatCapacity=3e5, UA=60.0, nelements=3, n=1.3, id="Rad")
        t_zone = 21.0
        excess = [40.0, 10.0, 0.2]
        x = torch.tensor([[t_zone + e for e in excess]], dtype=torch.float64)
        _, _, _, x_next, outputs = _step(heater, x, t_zone, 0.0)

        c_el = 1e5  # 3e5 J/K over three elements
        to_room = 0.0
        after = []
        for e in excess:
            ua_i = 20.0 * (max(e, 0.5) / 20.0) ** 0.3
            after.append(e * math.exp(-ua_i * STEP / c_el))
            to_room += ua_i * after[-1]
        # By hand: UA_i = 24.6229, 16.2450 and 6.6132 W/K; the elements give
        # 849.645 + 147.364 + 1.271 = 998.280 W.
        self.assertAlmostEqual(to_room, 998.2797, places=3)
        torch.testing.assert_close(x_next[0] - t_zone, torch.tensor(after, dtype=torch.float64), rtol=1e-9, atol=1e-9)
        self.assertAlmostEqual(float(outputs["toRoomPower"][0]), to_room, delta=1e-9 * to_room)
        self.assertAlmostEqual(float(outputs["outletWaterTemperature"][0]), t_zone + after[-1], places=8)
        self.assertEqual(float(outputs["toRadiatorPower"][0]), 0.0)
        # The linear law (20 W/K per element) gives 890.468 W: less from the
        # element above theta_ref, more from those below it.
        linear = sum(20.0 * e * math.exp(-20.0 * STEP / c_el) for e in excess)
        self.assertAlmostEqual(linear, 890.4681, places=3)

    def test_the_step_with_flow_is_the_exact_step_at_the_start_excess(self):
        heater = tb.SpaceHeaterSystem(thermalMassHeatCapacity=3e5, UA=60.0, nelements=3, n=1.3, id="Rad")
        for t_zone, start in ((21.0, [52.0, 41.0, 33.0]), (20.0, [25.0, 21.3, 19.0])):
            with self.subTest(start=start):
                x = torch.tensor([start], dtype=torch.float64)
                _, _, _, x_next, outputs = _step(heater, x, t_zone, FLOW)
                x_ref, to_room = _zoh_by_hand(x[0], t_zone, FLOW, 1.3)
                torch.testing.assert_close(x_next[0], x_ref, rtol=1e-10, atol=1e-9)
                self.assertAlmostEqual(float(outputs["toRoomPower"][0]), to_room, delta=1e-8 * abs(to_room) + 1e-8)
                self.assertAlmostEqual(
                    float(outputs["toRadiatorPower"][0]), FLOW * CP * (T_SUPPLY - float(x_ref[-1])), places=6
                )

    def test_copies_and_settings_per_radiator(self):
        """Two copies in one call (different UA and zone temperatures) give
        what each gives alone; theta_ref and theta_min move the factor."""
        heater = tb.SpaceHeaterSystem(
            thermalMassHeatCapacity=3e5, UA=60.0, nelements=3, n=1.25, theta_ref=30.0, theta_min=2.0, id="Rad"
        )
        x = torch.tensor([[50.0, 40.0, 22.0], [35.0, 30.0, 26.0]], dtype=torch.float64)
        _, _, _, x_next, outputs = _step(heater, x, [21.0, 24.5], [FLOW, 0.01], ua=[60.0, 35.0])
        for k, (t_zone, flow, ua) in enumerate(((21.0, FLOW, 60.0), (24.5, 0.01, 35.0))):
            x_ref, to_room = _zoh_by_hand(x[k], t_zone, flow, 1.25, ua=ua, theta_ref=30.0, theta_min=2.0)
            torch.testing.assert_close(x_next[k], x_ref, rtol=1e-10, atol=1e-9)
            self.assertAlmostEqual(float(outputs["toRoomPower"][k]), to_room, delta=1e-8 * abs(to_room) + 1e-8)

    def test_the_step_traces_whole(self):
        heater = tb.SpaceHeaterSystem(thermalMassHeatCapacity=3e5, UA=60.0, nelements=3, n=1.3, id="Rad")
        x = torch.tensor([[52.0, 41.0, 33.0]], dtype=torch.float64)
        _, inputs, params, x_next, outputs = _step(heater, x, 21.0, FLOW)
        torch._dynamo.reset()
        step = torch.compile(lambda x, u: heater.forward(x, u, params, STEP), backend="eager", fullgraph=True)
        x_c, out_c = step(x, inputs)
        # traced, the step discretises with the matmul-only exponential
        torch.testing.assert_close(x_c, x_next, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(out_c["toRoomPower"], outputs["toRoomPower"], rtol=1e-9, atol=1e-7)


class TestNotFused(unittest.TestCase):
    def test_the_radiator_is_no_end_of_a_fusable_arc(self):
        model = _rooms([1.3], model_id="exponent_unfused")
        radiator, zone = model.components["Radiator0"], model.components["Zone0"]
        self.assertIs(radiator.fusable, False)
        self.assertEqual(model.simulation_model._fused_components, {})
        self.assertEqual(model.simulation_model._fusable_arcs(), [])
        edge = Edge(sender=radiator, output_port="toRoomPower", output_slot=None, receiver=zone,
                    input_port="heatGain", input_slot=None)
        self.assertFalse(_is_fusable(edge))

    def test_it_runs_in_the_functional_engine_as_in_object_mode(self):
        model = _rooms([1.3], model_id="exponent_functional")
        radiator = model.components["Radiator0"]
        ports = ("toRoomPower", "toRadiatorPower", "outletWaterTemperature")
        _simulate(model)
        reference = {port: _series(radiator.output[port]) for port in ports}
        reference["room"] = _series(model.components["Zone0"].output["indoorTemperature"])
        self.assertGreater(float(reference["toRoomPower"].max()), 500.0)
        _simulate(model, execution_mode="functional", execution_backend="eager")
        for port in ports:
            torch.testing.assert_close(_series(radiator.output[port]), reference[port], rtol=1e-9, atol=1e-7, msg=port)

        # The same radiator with the linear law, unfused as well: running
        # above theta_ref, the exponent gives more heat (by 2 % here: the
        # water flow, not the conductance, limits this radiator).
        linear = _rooms([1.0], fuse=False, model_id="exponent_functional_linear")
        _simulate(linear)
        to_room_linear = _series(linear.components["Radiator0"].output["toRoomPower"])
        self.assertGreater(float(reference["toRoomPower"][-1]), 1.01 * float(to_room_linear[-1]))

        # The gradient of the summed water-side power with respect to UA.
        end = START + datetime.timedelta(hours=4)
        model.initialize([START], [end], [int(STEP)])
        simulator = tb.Simulator(model, execution_mode="functional")
        layout, functional_model = simulator.build_functional_model(
            theta_spec=[(radiator, "UA")], outputs=[(radiator, "toRadiatorPower")], step_size=[int(STEP)]
        )
        recording = simulator.record_exogenous_inputs(functional_model, [START], [end], [int(STEP)], layout=layout)

        def run(value):
            return simulator.rollout_functional(
                functional_model, recording.Y0[0], value, recording.exogenous_tape[0], transform_mode=True
            )

        ua = float(radiator.UA.get().reshape(-1)[0])
        theta = torch.tensor([ua], dtype=torch.float64, requires_grad=True)
        out = run(theta)
        torch.testing.assert_close(out[:, 0].detach(), reference["toRadiatorPower"].double(), rtol=1e-9, atol=1e-7)
        (grad,) = torch.autograd.grad(out[:, 0].sum(), theta)
        self.assertTrue(bool(torch.isfinite(grad).all()))
        self.assertNotEqual(float(grad), 0.0)
        h = 1e-4 * ua
        with torch.no_grad():
            plus = run(torch.tensor([ua + h], dtype=torch.float64))[:, 0].sum()
            minus = run(torch.tensor([ua - h], dtype=torch.float64))[:, 0].sum()
        torch.testing.assert_close(grad[0], (plus - minus) / (2 * h), rtol=1e-5, atol=1e-8)

    def test_a_radiator_fused_before_n_changed_refuses_to_run(self):
        model = _rooms([1.0], model_id="exponent_changed")
        self.assertEqual(len(model.simulation_model._fused_components), 1)
        model.components["Radiator0"].n = 1.3
        with self.assertRaisesRegex(ValueError, "cannot be fused"):
            _simulate(model)
        model.load(draw_semantic_model=False, draw_simulation_model=False)
        self.assertEqual(model.simulation_model._fused_components, {})
        _simulate(model)


class TestBatched(unittest.TestCase):
    def test_copies_batch_by_their_exponent(self):
        """Radiators 0 and 1 (n = 1.3) are one batched copy, radiator 2 (n =
        1.5) another, radiator 3 (n = 1) fuses with its room when fusion is
        on; every radiator gives what it gives unbatched."""
        exponents = (1.3, 1.3, 1.5, 1.0)
        for fuse in (True, False):
            with self.subTest(fuse=fuse):
                reference = _rooms(exponents, fuse=fuse, model_id=f"exponent_ref_{fuse}")
                self.assertEqual(len(reference.simulation_model._fused_components), 1 if fuse else 0)
                _simulate(reference)
                model = _rooms(exponents, fuse=fuse, model_id=f"exponent_src_{fuse}")
                batched = model.batch_components()
                MODEL_IDS.append(batched.id)
                batched.load(draw_semantic_model=False, draw_simulation_model=False, enable_fusion=fuse)
                meta, _ = model._component_to_meta["Radiator0"]
                self.assertIs(model._component_to_meta["Radiator1"][0], meta)
                self.assertEqual((meta.n_c, meta.n, meta.fusable), (2, 1.3, False))
                metas = {id(model._component_to_meta[f"Radiator{k}"][0]) for k in range(4)}
                self.assertEqual(len(metas), 3)
                self.assertEqual(model._component_to_meta["Radiator2"][0].n, 1.5)
                self.assertEqual(len(batched.simulation_model._fused_components), 1 if fuse else 0)
                for mode in ("object", "functional"):
                    kwargs = {"execution_mode": mode}
                    if mode == "functional":
                        kwargs["execution_backend"] = "eager"
                    _simulate(batched, **kwargs)
                    for k in range(4):
                        for cid, port in ((f"Radiator{k}", "toRoomPower"), (f"Radiator{k}", "toRadiatorPower"),
                                          (f"Zone{k}", "indoorTemperature")):
                            torch.testing.assert_close(
                                _instance_series(model, cid, port, batched=True),
                                _instance_series(reference, cid, port),
                                rtol=1e-9, atol=1e-7, msg=f"{mode} {cid}.{port}",
                            )


class TestSaved(unittest.TestCase):
    def test_serialize_and_load_keep_the_exponent(self):
        model_id = "exponent_saved"
        model = _rooms([1.3], model_id=model_id, theta_ref=25.0, theta_min=1.0)
        _simulate(model, execution_mode="object")
        reference = _series(model.components["Zone0"].output["indoorTemperature"])
        model.serialize()
        path, _ = model._simulation_model._semantic_model.get_dir(filename="instance_graph.ttl")

        reloaded = tb.Model(id=model_id + "_reloaded")
        reloaded.load(filename=path, draw_semantic_model=False, draw_simulation_model=False)
        radiator = reloaded.components["Radiator0"]
        self.assertEqual((radiator.n, radiator.theta_ref, radiator.theta_min), (1.3, 25.0, 1.0))
        self.assertIs(radiator.fusable, False)
        self.assertEqual(reloaded.simulation_model._fused_components, {})
        _simulate(reloaded, execution_mode="object")
        torch.testing.assert_close(_series(reloaded.components["Zone0"].output["indoorTemperature"]), reference)

    def test_check_system_passes(self):
        check_system(
            tb.SpaceHeaterSystem(id="heater", thermalMassHeatCapacity=2e5, UA=45.0, nelements=3, n=1.3),
            {"supplyWaterTemperature": 60.0, "waterFlowRate": 0.02, "indoorTemperature": 20.0},
        )


class TestSettings(unittest.TestCase):
    def test_the_settings_are_checked(self):
        for kwargs in ({"n": 0.9}, {"n": 2.5}, {"n": float("nan")}, {"theta_ref": 0.0}, {"theta_min": -1.0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                tb.SpaceHeaterSystem(UA=60.0, id="Rad", **kwargs)
        heater = tb.SpaceHeaterSystem(UA=60.0, id="Rad")
        with self.assertRaises(ValueError):
            heater.n = 3.0
        self.assertEqual(heater.n, 1.0)

    def test_fusable_reads_false_while_n_is_not_one(self):
        self.assertIs(tb.SpaceHeaterSystem(UA=60.0, id="Rad").fusable, True)
        self.assertIs(tb.SpaceHeaterSystem(UA=60.0, id="Rad", n=1.3).fusable, False)
        self.assertIs(tb.SpaceHeaterSystem(UA=60.0, id="Rad", n=1.3, fusable=True).fusable, False)
        self.assertIs(tb.SpaceHeaterSystem(UA=60.0, id="Rad", fusable=False).fusable, False)
        heater = tb.SpaceHeaterSystem(UA=60.0, id="Rad")
        heater.n = 1.3
        self.assertIs(heater.fusable, False)
        heater.n = 1.0
        self.assertIs(heater.fusable, True)
        heater.fusable = False
        self.assertIs(heater.fusable, False)


if __name__ == "__main__":
    unittest.main()
