import os
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "functionals" / "functional.sh"


@pytest.fixture
def functional_environment(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    command = bin_dir / "clgpry-run"
    command.write_text(
        """#!/usr/bin/env python
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
mode = "default"
with open(os.environ["CALL_LOG"], "a") as log:
    log.write(mode + "\\n")
if os.environ.get("OMIT_BENCHMARK") != mode:
    status = "error: test failure" if os.environ.get("FAIL_MODE") == mode else "success"
    Path("benchmark_info.json").write_text(json.dumps({
        "status": status,
        "arguments": {
            "test_only": "--test-only" in args,
        },
    }))
if "--test-only" not in args and not os.environ.get("OMIT_PLOT"):
    plot = Path(args[args.index("--checkpoint") + 1]) / "images" / "surrogate_corner.png"
    plot.parent.mkdir(parents=True, exist_ok=True)
    plot.write_text("plot")
"""
    )
    command.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "CSL_DIR": str(tmp_path),
        "CLGPRY_FUNCTIONAL_OUTPUT_DIR": str(tmp_path / "output"),
        "CALL_LOG": str(tmp_path / "calls"),
    }


def test_smoke_test_checks_both_runner_modes(functional_environment):
    functional_environment["CLGPRY_FUNCTIONAL_TEST_ONLY"] = "true"
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=functional_environment, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert Path(functional_environment["CALL_LOG"]).read_text().splitlines() == [
        "default"
    ]


@pytest.mark.parametrize("failure", ["FAIL_MODE", "OMIT_BENCHMARK"])
@pytest.mark.parametrize("mode", ["default"])
def test_smoke_test_rejects_failed_or_missing_benchmark(
    functional_environment, failure, mode
):
    functional_environment["CLGPRY_FUNCTIONAL_TEST_ONLY"] = "true"
    functional_environment[failure] = mode
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=functional_environment, capture_output=True, text=True
    )

    assert result.returncode != 0



@pytest.mark.parametrize("omit_plot", [False, True])
def test_full_run_requires_corner_plot(functional_environment, omit_plot):
    functional_environment.pop("CLGPRY_FUNCTIONAL_TEST_ONLY", None)
    if omit_plot:
        functional_environment["OMIT_PLOT"] = "1"
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=functional_environment, capture_output=True, text=True
    )

    assert (result.returncode == 0) is not omit_plot
