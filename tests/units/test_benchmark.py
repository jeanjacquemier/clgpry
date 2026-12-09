import json
from argparse import Namespace

from clgpry import benchmark


def test_write_benchmark_file_records_arguments_host_and_priors(monkeypatch, tmp_path):
    run_dir = tmp_path
    (run_dir / "priors.ini").write_text("[priors]\nomega = 0.2\n")
    monkeypatch.setattr(benchmark, "_cpu_model", lambda: "test CPU")
    monkeypatch.setattr(benchmark, "_meminfo_total", lambda: 1234)
    monkeypatch.setattr(benchmark, "_package_versions", lambda names: {n: "1.0" for n in names})
    monkeypatch.setattr(benchmark.socket, "gethostname", lambda: "test-host")
    monkeypatch.setattr(benchmark.platform, "platform", lambda: "test-platform")
    monkeypatch.setattr(benchmark.os, "sched_getaffinity", lambda _pid: {1, 2})
    monkeypatch.setattr(benchmark.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(benchmark.os, "getloadavg", lambda: (0.1, 0.2, 0.3))
    monkeypatch.setattr(benchmark.sys, "argv", ["clgpry-run", "--test"])
    args = Namespace(priors_path="priors.ini", other="value")

    benchmark.write_benchmark_file(str(run_dir), args, 2, "success", 3.5, object())

    info = json.loads((run_dir / "benchmark_info.json").read_text())
    assert info["status"] == "success"
    assert info["run_wall_time_s"] == 3.5
    assert info["arguments"]["other"] == "value"
    assert info["priors_file"] == "priors.ini"
    assert "omega = 0.2" in info["priors_content"]
    assert info["mpi_processes"] == 2
    assert info["host"]["hostname"] == "test-host"
    assert info["host"]["cpu_affinity"] == 2
    assert info["host"]["cpu_model"] == "test CPU"
    assert info["packages"]["numpy"] == "1.0"
    assert info["command_line"] == ["clgpry-run", "--test"]


def test_cpu_model_reads_linux_cpuinfo_and_falls_back(monkeypatch):
    original_open = open

    def cpuinfo(path, *args, **kwargs):
        if path == "/proc/cpuinfo":
            return original_open(__file__, *args, **kwargs)
        raise AssertionError(path)

    monkeypatch.setattr("builtins.open", cpuinfo)
    assert benchmark._cpu_model() == benchmark.platform.processor()

    def with_model(path, *args, **kwargs):
        if path == "/proc/cpuinfo":
            from io import StringIO

            return StringIO("processor: 0\nmodel name : Example CPU\n")
        raise AssertionError(path)

    monkeypatch.setattr("builtins.open", with_model)
    assert benchmark._cpu_model() == "Example CPU"


def test_meminfo_total_parses_value_and_returns_none_on_invalid_data(monkeypatch):
    from io import StringIO

    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: StringIO("MemTotal: 2048 kB\n"))
    assert benchmark._meminfo_total() == 2048
    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: StringIO("invalid\n"))
    assert benchmark._meminfo_total() is None


def test_package_versions_handles_missing_distributions(monkeypatch):
    from importlib import metadata

    def version(name):
        if name == "installed":
            return "2.4"
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", version)

    assert benchmark._package_versions(["installed", "missing"]) == {
        "installed": "2.4",
        "missing": None,
    }
