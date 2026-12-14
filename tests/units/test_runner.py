from unittest.mock import Mock

import numpy as np
import pytest

from clgpry import runner


def test_load_sampler_options_reads_known_values_and_trailing_commas(tmp_path):
    config = tmp_path / "sampler.ini"
    config.write_text(
        "[grpy]\nn_initial = 12,\nmax_initial = 40\nmax_total = 90,\n"
        "[other]\nn_initial = 100\n"
    )

    assert runner._load_sampler_option_form_ini(str(config)) == {
        "n_initial": 12,
        "max_initial": 40,
        "max_total": 90,
    }


def test_load_sampler_options_returns_empty_when_section_or_values_absent(tmp_path):
    no_section = tmp_path / "no_section.ini"
    no_section.write_text("[other]\nvalue = 1\n")
    empty_section = tmp_path / "empty_section.ini"
    empty_section.write_text("[grpy]\n")

    assert runner._load_sampler_option_form_ini(str(no_section)) == {}
    assert runner._load_sampler_option_form_ini(str(empty_section)) == {}


def test_load_sampler_options_rejects_non_integer_values(tmp_path):
    config = tmp_path / "invalid.ini"
    config.write_text("[grpy]\nn_initial = many\n")

    with pytest.raises(ValueError):
        runner._load_sampler_option_form_ini(str(config))


class FakePipeline:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.bounds = [[0.0, 1.0], [1.0, 2.0]]
        self.ref_bounds = [None, None]
        self.PARAM_NAMES = [("section", "x"), ("section", "y")]
        self.LATEX_LABELS = {}
        self.loglike_values = []
        self.test_deltas = []
        self.counter_printed = False

    def get_param_names(self, **kwargs):
        return ["$x$", "$y$"]

    def test(self, delta):
        self.test_deltas.append(delta)
        self.loglike_values.append(-delta)

    def print_loglike_counter(self):
        self.counter_printed = True


class FakeRunner:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.run_called = False

    def run(self):
        self.run_called = True


@pytest.fixture
def runner_fakes(monkeypatch):
    pipes = []
    runners = []

    def make_pipe(**kwargs):
        pipe = FakePipeline(**kwargs)
        pipes.append(pipe)
        return pipe

    def make_runner(*args, **kwargs):
        instance = FakeRunner(*args, **kwargs)
        runners.append(instance)
        return instance

    monkeypatch.setattr(runner, "ClusterLikelihoodPipeline", make_pipe)
    monkeypatch.setattr(runner, "Runner", make_runner)
    return pipes, runners


def test_exec_runner_runs_sampling_and_persists_values(
    monkeypatch, tmp_path, runner_fakes
):
    pipes, runners = runner_fakes
    sampler = tmp_path / "sampler.ini"
    sampler.write_text("[grpy]\nn_initial = 8\nmax_initial = 20\n")
    monkeypatch.chdir(tmp_path)

    result = runner.exec_runner(
        std_path="/cosmosis",
        priors_path="/priors.ini",
        sampler_path=str(sampler),
        likelihood_source="/likelihood.py",
        data_sacc_path="/clusters.sacc",
        is_main=True,
        checkpoint="checkpoint",
        test_only=False,
        modules_verbose=True,
    )

    instance, pipe, status, wall_time = result
    assert status == "success"
    assert wall_time >= 0
    assert instance.run_called
    assert pipe is pipes[0]
    assert pipe.init_kwargs["modules_verbose"] is True
    assert pipe.init_kwargs["data_sacc_path"] == "/clusters.sacc"
    assert instance.kwargs["options"] == {"n_initial": 8, "max_initial": 20}
    assert instance.kwargs["ref_bounds"] == [None, None]
    assert pipe.counter_printed
    np.testing.assert_array_equal(np.load("loglike_values.npy"), [])


def test_exec_runner_test_only_calls_pipeline_test_twice(
    monkeypatch, tmp_path, runner_fakes
):
    pipes, runners = runner_fakes
    sampler = tmp_path / "sampler.ini"
    sampler.write_text("[grpy]\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner.np.random, "rand", lambda: 0.5)

    instance, pipe, status, _ = runner.exec_runner(
        std_path="/cosmosis",
        priors_path="/priors.ini",
        sampler_path=str(sampler),
        likelihood_source="/likelihood.py",
        data_sacc_path="/clusters.sacc",
        is_main=False,
        checkpoint="checkpoint",
        test_only=True,
    )

    assert status == "success"
    assert not instance.run_called
    assert pipe.test_deltas == [0.0005, 0.0005]
    assert pipe.counter_printed
    np.testing.assert_allclose(np.load("loglike_values.npy"), [-0.0005, -0.0005])


def test_exec_runner_with_cobaya_passes_model_to_gpry(
    monkeypatch, tmp_path, runner_fakes
):
    _, runners = runner_fakes
    sampler = tmp_path / "sampler.ini"
    sampler.write_text("[grpy]\nn_initial = 8\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "HAS_COBAYA", True)

    model = object()
    cobaya_wrapper = Mock()
    cobaya_wrapper.get_cobaya_model.return_value = model
    wrapper_args = {}

    def build_wrapper(pipe, param_names, labels=None, is_main=False):
        wrapper_args.update(
            pipe=pipe,
            param_names=param_names,
            labels=labels,
            is_main=is_main,
        )
        return cobaya_wrapper

    monkeypatch.setattr(runner, "build_cobaya_model_wrapper", build_wrapper)

    instance, pipe, returned_wrapper, status, _ = runner.exec_runner_with_cobaya(
        std_path="/cosmosis",
        priors_path="/priors.ini",
        sampler_path=str(sampler),
        likelihood_source="/likelihood.py",
        data_sacc_path="/clusters.sacc",
        is_main=True,
        checkpoint="checkpoint",
        test_only=False,
    )

    assert status == "success"
    assert returned_wrapper is cobaya_wrapper
    assert wrapper_args["pipe"] is pipe
    assert wrapper_args["param_names"] == ["x", "y"]
    assert instance.args == (model,)
    assert "bounds" not in instance.kwargs
    assert "ref_bounds" not in instance.kwargs
    assert "params" not in instance.kwargs
    assert instance.run_called
    cobaya_wrapper.close.assert_not_called()


def test_exec_runner_records_runner_failure_and_still_saves(monkeypatch, tmp_path):
    class BrokenRunner(FakeRunner):
        def run(self):
            raise RuntimeError("sampling failed")

    monkeypatch.setattr(runner, "ClusterLikelihoodPipeline", FakePipeline)
    monkeypatch.setattr(runner, "Runner", BrokenRunner)
    sampler = tmp_path / "sampler.ini"
    sampler.write_text("")
    monkeypatch.chdir(tmp_path)

    _, pipe, status, _ = runner.exec_runner(
        std_path="/cosmosis",
        priors_path="/priors.ini",
        sampler_path=str(sampler),
        likelihood_source="/likelihood.py",
        data_sacc_path="/clusters.sacc",
        is_main=False,
        checkpoint="checkpoint",
        test_only=False,
    )

    assert status == "error: RuntimeError('sampling failed')"
    assert pipe.counter_printed
    assert np.load("loglike_values.npy").size == 0
