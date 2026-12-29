import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from test_support import write_executable

check = runpy.run_path(str(SCRIPTS / "check-setup-stages"))["check"]

ZERO_CENSUS = {
    "accepted": 0,
    "prepared": 0,
    "cutout": 0,
    "lit_resume": 0,
    "walk_exit": 0,
    "opaque_endpoint": 0,
    "surface_queue_peak": 0,
}


def run_fake_vork(stderr_lines, surface_census=True):
    with tempfile.TemporaryDirectory() as directory:
        worker = Path(directory) / "vork"
        body = "#!/bin/sh\ncat <<'EOF' >&2\n" + "\n".join(stderr_lines) + "\nEOF\n"
        write_executable(worker, body)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = check(worker, "scene.json", [], {}, surface_census=surface_census)
        return status, stderr.getvalue()


class SetupStagesTest(unittest.TestCase):

    def test_independent_queue_counts_detect_a_missing_preparation(self):
        census = {**ZERO_CENSUS, "prepared": 5, "accepted": 3, "cutout": 2, "surface_queue_peak": 5}
        for actual, expected in [(5, 0), (4, 1)]:
            status, _ = run_fake_vork([
                "vork fixed stage hit: Surface",
                f"path stage profile sample=0 tile=0 round=0 mode=0 items={actual} gpu_ms=0.1",
                f"surface-census {json.dumps(census)}",
            ])
            self.assertEqual(status, expected)


    def test_missing_surface_census_fields_fail(self):
        for payload in ["{}", *(json.dumps({k: v for k, v in ZERO_CENSUS.items() if k != drop}) for drop in ZERO_CENSUS)]:
            with self.subTest(payload=payload):
                status, _ = run_fake_vork([
                    "vork fixed stage hit: Surface",
                    "path stage profile sample=0 tile=0 round=0 mode=0 items=0 gpu_ms=0.1",
                    f"surface-census {payload}",
                ])
                self.assertEqual(status, 1)

        incomplete = {k: v for k, v in ZERO_CENSUS.items() if k != "cutout"}
        status, _ = run_fake_vork([
            "vork fixed stage hit: Surface",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=0 gpu_ms=0.1",
            f"surface-census {json.dumps(ZERO_CENSUS)}",
            f"surface-census {json.dumps(incomplete)}",
        ])
        self.assertEqual(status, 1)

    def test_invalid_surface_census_values_and_json_fail(self):
        bad_payloads = [
            "{",
            "[]",
            "0",
            json.dumps({**ZERO_CENSUS, "accepted": True}),
            json.dumps({**ZERO_CENSUS, "accepted": False}),
            json.dumps({**ZERO_CENSUS, "accepted": -1}),
            json.dumps({**ZERO_CENSUS, "accepted": 1.0}),
            json.dumps({**ZERO_CENSUS, "accepted": "0"}),
            json.dumps({**ZERO_CENSUS, "accepted": None}),
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                status, _ = run_fake_vork([
                    "vork fixed stage hit: Surface",
                    "path stage profile sample=0 tile=0 round=0 mode=0 items=0 gpu_ms=0.1",
                    f"surface-census {payload}",
                ])
                self.assertEqual(status, 1)
