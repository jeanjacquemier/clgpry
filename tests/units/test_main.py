import sys
import types
from unittest.mock import Mock

import pytest

from clgpry import main as cli


class FakeRunner:
    def __init__(self):
        self.calls = []

    def plot_progress(self):
        self.calls.append("plot_progress")

    def generate_mc_sample(self):
        self.calls.append("generate_mc_sample")

    def plot_mc(self):
        self.calls.append("plot_mc")


def _arguments(monkeypatch, tmp_path, *extra):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "clgpry-run",
            "--priors-path",
            "priors.ini",
            "--std-path",
            "cosmosis",
            "--data-sacc-path",
            "clusters.sacc",
            "--sampler-ini",
            "sampler.ini",
            *extra,
        ],
    )


def test_run_configures_paths_executes_and_runs_postprocessing(monkeypatch, tmp_path):
    _arguments(monkeypatch, tmp_path)
    fake_runner = FakeRunner()
    samples = Mock()
    last_mc_samples = Mock(return_value=samples)
    monkeypatch.setattr(fake_runner, "last_mc_samples", last_mc_samples, raising=False)
    pipe = object()
    calls = {}
    monkeypatch.setattr(
        cli,
        "exec_runner",
        lambda **kwargs: calls.update(exec_kwargs=kwargs)
        or (fake_runner, pipe, "success", 1.25),
    )
    monkeypatch.setattr(
        cli,
        "write_benchmark_file",
        lambda *args: calls.update(benchmark_args=args),
    )


    cli._run()

    assert calls["exec_kwargs"]["test_only"] is False
    assert calls["exec_kwargs"]["modules_verbose"] is False
    assert calls["exec_kwargs"]["checkpoint"] == "gpry_output"
    assert calls["exec_kwargs"]["priors_path"].endswith("/priors.ini")
    assert calls["exec_kwargs"]["data_sacc_path"] == str(tmp_path / "clusters.sacc")
    assert calls["benchmark_args"][1].priors_path == "priors.ini"
    last_mc_samples.assert_called_once_with(as_pandas=True)
    samples.to_pickle.assert_called_once_with("samples.pkl")
    assert fake_runner.calls == [
        "generate_mc_sample",
        "plot_progress",
        "plot_mc",
    ]


def test_run_test_only_skips_postprocessing_and_passes_data_path(monkeypatch, tmp_path):
    monkeypatch.setenv("CLG_DATA", "previous.sacc")
    _arguments(monkeypatch, tmp_path, "--test-only", "--module-verbose")
    fake_runner = FakeRunner()
    calls = {}
    monkeypatch.setattr(
        cli,
        "exec_runner",
        lambda **kwargs: calls.update(exec_kwargs=kwargs)
        or (fake_runner, object(), "success", 0.1),
    )
    monkeypatch.setattr(cli, "write_benchmark_file", lambda *args: None)

    cli._run()

    assert calls["exec_kwargs"]["test_only"] is True
    assert calls["exec_kwargs"]["modules_verbose"] is True
    assert calls["exec_kwargs"]["data_sacc_path"] == str(tmp_path / "clusters.sacc")
    assert cli.os.environ["CLG_DATA"] == "previous.sacc"
    assert fake_runner.calls == []
    assert not (tmp_path / "mc_sample.pkl").exists()
    assert not (tmp_path / "samples.pkl").exists()


def test_run_with_cobaya_keeps_model_open_through_postprocessing(
    monkeypatch, tmp_path
):
    _arguments(monkeypatch, tmp_path, "--use-cobaya")
    fake_runner = FakeRunner()
    samples = Mock()
    last_mc_samples = Mock(return_value=samples)
    monkeypatch.setattr(fake_runner, "last_mc_samples", last_mc_samples, raising=False)
    pipe = object()
    events = []
    cobaya_wrapper = types.SimpleNamespace(
        close=lambda: events.append("close_model")
    )
    monkeypatch.setattr(
        cli,
        "exec_runner_with_cobaya",
        lambda **kwargs: (fake_runner, pipe, cobaya_wrapper, "success", 1.0),
    )
    monkeypatch.setattr(cli, "write_benchmark_file", lambda *args: None)

    cli._run()

    last_mc_samples.assert_called_once_with(as_pandas=True)
    samples.to_pickle.assert_called_once_with("samples.pkl")
    assert fake_runner.calls == [
        "generate_mc_sample",
        "plot_progress",
        "plot_mc",
    ]
    assert events == ["close_model"]


def test_main_reraises_failures_after_aborting(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_run", lambda: (_ for _ in ()).throw(RuntimeError("failed")))
    monkeypatch.setattr(cli, "_abort_all", lambda: calls.append("abort"))

    with pytest.raises(RuntimeError, match="failed"):
        cli.main()

    assert calls == ["abort"]


@pytest.mark.parametrize(("exit_code", "should_abort"), [(0, False), (2, True)])
def test_main_handles_system_exit_codes(monkeypatch, exit_code, should_abort):
    calls = []
    monkeypatch.setattr(
        cli, "_run", lambda: (_ for _ in ()).throw(SystemExit(exit_code))
    )
    monkeypatch.setattr(cli, "_abort_all", lambda: calls.append("abort"))

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == exit_code
    assert bool(calls) is should_abort


def test_abort_all_does_nothing_without_mpi(monkeypatch):
    monkeypatch.delitem(sys.modules, "mpi4py", raising=False)
    cli._abort_all()


def test_abort_all_aborts_only_multi_rank_jobs(monkeypatch):
    calls = []
    comm = types.SimpleNamespace(
        Get_size=lambda: 2,
        Abort=lambda code: calls.append(code),
    )
    mpi4py = types.ModuleType("mpi4py")
    mpi4py.MPI = types.SimpleNamespace(COMM_WORLD=comm)
    monkeypatch.setitem(sys.modules, "mpi4py", mpi4py)

    cli._abort_all()

    assert calls == [1]
