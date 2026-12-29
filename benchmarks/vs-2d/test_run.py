"""Regression tests for replay selection, failure reporting and binary identity."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run

PIN = "a" * 40


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name).resolve()
        self.out = self.work / "evidence"
        self.scene = {
            "id": "slack-thread", "width": 1920, "height": 1080, "fps": 30,
            "frames": 930, "inputs": [], "engines": {},
        }
        self.suite = {"versions": {"vork": PIN, "fframes": PIN, "remotion": "4.0.548"},
                      "scenes": [self.scene]}

    def add_engine(self, engine, version=None):
        program = self.work / engine
        if version:
            program.write_text(f"#!/bin/sh\nprintf '%s\\n' '{version}'\n")
            program.chmod(0o755)
        self.scene["engines"][engine] = {
            "encoder": "libx264", "command": [str(program), "{out}"],
        }
        return program

    def replay(self, *args, statuses=("ok",) * 4):
        (self.work / "suite.json").write_text(json.dumps(self.suite))
        output = StringIO()
        rows = [{"scene": self.scene["id"], "engine": "remotion", "repetition": i,
                 "status": status, "wall_seconds": 2.0} for i, status in enumerate(statuses)]
        with (patch.object(sys, "argv", ["run.py", str(self.work), str(self.out), *args]),
              patch.object(run, "machine", return_value={}),
              patch.object(run, "trial", side_effect=rows) as trial,
              redirect_stdout(output), redirect_stderr(output)):
            status = run.main()
        evidence = json.loads((self.out / "trials.json").read_text()) if (self.out / "trials.json").exists() else {}
        return status, output.getvalue(), evidence, trial

    def test_failed_and_invalid_trials_make_cell_fail(self):
        self.add_engine("remotion")
        status, output, evidence, _ = self.replay(
            statuses=("timeout", "failed", "mismatched_output", "uniform_review_frame"))
        self.assertEqual(status, 1)
        self.assertIn("slack-thread remotion: FAILED", output)
        for name in ("timeout", "failed", "mismatched_output", "uniform_review_frame"):
            self.assertIn(name, output.split("slack-thread remotion: FAILED")[-1])
        self.assertEqual(len(evidence["trials"]), 4)


    def test_each_export_checks_declared_frame_content(self):
        self.add_engine("remotion")
        spec = self.scene["engines"]["remotion"]
        fixture = self.work / "sample.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=c=0x29334a:s=16x16:r=30", "-frames:v", "1",
                        "-c:v", "libx264", "-threads", "1", fixture], check=True)
        self.out.mkdir()
        scene = dict(self.scene, id="renamed", width=16, height=16, frames=1,
                     review={"content": "solid", "rgb": [41, 51, 74], "codec_tolerance": 4})

        def export(command, *_args):
            Path(command[-1]).write_bytes(fixture.read_bytes())
            return 0.1, 0, {}

        with patch.object(run, "export", side_effect=export):
            for repetition in (0, 1, 2, 3):
                row = run.trial(scene, "remotion", spec, self.work, self.out, repetition, 10)
                self.assertEqual(row["status"], "ok", row)
            self.assertEqual(list(self.out.glob("*.png")), [self.out / "renamed-remotion.png"])
            scene["review"]["rgb"] = [255, 0, 0]
            row = run.trial(scene, "remotion", spec, self.work, self.out, 2, 10)
            self.assertEqual(row["status"], "unexpected_review_frame_color", row)
            scene["review"] = {"content": "nonuniform"}
            row = run.trial(scene, "remotion", spec, self.work, self.out, 3, 10)
            self.assertEqual(row["status"], "uniform_review_frame", row)


    def test_vork_mismatch_is_refused(self):
        program = self.add_engine("vork", f"vork 0.8.0-dev (commit {'b' * 40}; API v2)")
        status, output, evidence, trial = self.replay()
        self.assertEqual(status, 1)
        self.assertIn("slack-thread vork: FAILED", output)
        self.assertIn(PIN, output)
        self.assertEqual(evidence["binaries"][0]["sha256"], hashlib.sha256(program.read_bytes()).hexdigest())
        trial.assert_not_called()


if __name__ == "__main__":
    unittest.main()
