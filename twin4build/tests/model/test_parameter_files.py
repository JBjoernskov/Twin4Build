"""A load writes a component's parameter file only when its content changes: loading a model again leaves every file
untouched, and a file whose content differs from the model's is written back (26 Oct 2026: every load rewrote every
component's file, 2 778 on a large building's model).  A write replaces the file whole, so that another process
loading the same model never reads it half written (18 Nov 2026)."""
import json
import os
import stat
import tempfile
import threading
import time
import unittest

import twin4build as tb
from twin4build.model.simulation_model.simulation_model import _write_parameter_file
from twin4build.tests.estimator.example_fixture import load_model

tb._IS_TESTING = True


class TestParameterFiles(unittest.TestCase):
    def setUp(self):
        self.model = load_model()
        self.sim = self.model.simulation_model
        # the fixture sets its sensors' data files after the load: one load writes those (a genuine change)
        self.sim._load_parameters()
        self.files = {}
        for component in self.sim.components.values():
            path, exists = self.sim.get_dir(folder_list=["model_parameters", component.__class__.__name__],
                                            filename=f"{component.id}.json")
            if exists:
                self.files[component.id] = path
        self.assertTrue(self.files)

    def _stamps(self):
        return {cid: os.stat(path).st_mtime_ns for cid, path in self.files.items()}

    def test_loading_again_writes_nothing(self):
        before = self._stamps()
        self.sim._load_parameters()
        self.assertEqual(self._stamps(), before)

    def test_a_file_that_differs_is_written_back(self):
        cid, path = next(iter(self.files.items()))
        with open(path) as f:
            text = f.read()
        config = json.loads(text)
        config["_stale_entry_for_test"] = 1  # a file differing from what the model writes
        with open(path, "w") as f:
            json.dump(config, f, indent=4)
        others = {c: s for c, s in self._stamps().items() if c != cid}
        self.sim._load_parameters()
        with open(path) as f:
            self.assertNotIn("_stale_entry_for_test", json.load(f))
        self.assertEqual({c: s for c, s in self._stamps().items() if c != cid}, others)

    def test_a_write_back_leaves_no_temporary_file(self):
        cid, path = next(iter(self.files.items()))
        with open(path) as f:
            config = json.load(f)
        config["_stale_entry_for_test"] = 1
        with open(path, "w") as f:
            json.dump(config, f, indent=4)
        self.sim._load_parameters()
        self.assertEqual([n for n in os.listdir(os.path.dirname(path)) if n.endswith(".tmp")], [])


class TestAtomicParameterFile(unittest.TestCase):
    """Two processes loading one saved model: one rewrote a component's file while the other read it and got
    ``json.decoder.JSONDecodeError`` (``open(filename, "w")`` truncates first).  The file is now replaced whole."""

    def test_a_reader_never_sees_a_partial_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "component.json")
            _write_parameter_file(path, json.dumps({"i": -1}))
            failures, done = [], threading.Event()

            def read():
                while not done.is_set():
                    try:
                        with open(path) as f:
                            json.loads(f.read())
                    except PermissionError:  # Windows: the file replaced while it was opened
                        pass
                    except ValueError as error:
                        failures.append(error)
                    if os.name == "nt":  # a reader that never lets go leaves Windows no moment to replace the file
                        time.sleep(0.001)

            def write(k):
                try:
                    for i in range(200):
                        _write_parameter_file(path, json.dumps({"k": k, "i": i, "pad": "x" * 50000}))
                except Exception as error:  # a writer that gives up fails the test, not only its thread
                    failures.append(error)

            reader = threading.Thread(target=read)
            writers = [threading.Thread(target=write, args=(k,)) for k in range(2)]
            reader.start()
            for w in writers:
                w.start()
            for w in writers:
                w.join()
            done.set()
            reader.join()
            self.assertEqual(failures, [])
            self.assertEqual(os.listdir(d), ["component.json"])
            with open(path) as f:
                self.assertEqual(json.load(f)["i"], 199)

    @unittest.skipUnless(os.name == "posix", "file modes and the umask are POSIX")
    def test_the_file_mode_follows_the_umask(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "component.json")
            previous = os.umask(0o027)
            try:
                _write_parameter_file(path, "{}")
            finally:
                os.umask(previous)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o640)


if __name__ == "__main__":
    unittest.main()
