import math
import numpy as np
import pytest

from clgpry import pipeline
from clgpry.pipeline import ClusterLikelihoodPipeline


def _bare_pipeline():
    instance = ClusterLikelihoodPipeline.__new__(ClusterLikelihoodPipeline)
    instance.DEFAULT_COSMO = {"omega_c": 0.22, "omega_b": 0.045}
    instance.DEFAULT_FC = {"mass_distribution_mu0": 3.3, "mass_distribution_mu1": 1.0}
    instance.PARAM_NAMES = [
        ("cosmological_parameters", "omega_c"),
        ("firecrown_number_counts", "mass_distribution_mu0"),
    ]
    instance.BOUNDS = [[0.1, 0.5], [2.0, 4.0]]
    instance.bounds = [list(bound) for bound in instance.BOUNDS]
    instance.ref_bounds = [None, None]
    instance.verbose = False
    instance.loglike_call_count = 0
    instance.loglike_error_count = 0
    instance.loglike_values = []
    return instance



def test_load_priors_reads_defaults_bounds_and_reference_bounds(tmp_path, capsys):
    priors = tmp_path / "priors.ini"
    priors.write_text(
        "[cosmological_parameters]\n"
        "omega_c = 0.1 0.2 0.4\n"
        "omega_c_ref_bounds = 0.15 0.25\n"
        "omega_b = 0.05\n"
        "[firecrown_number_counts]\n"
        "mass_mu = 2 3 4\n"
        "mass_mu_ref_bounds = 2.5 3.5\n"
        "mass_sigma = 0.4\n"
    )

    cosmo, firecrown, bounds, names, ref_bounds = pipeline._load_priors_from_ini(
        priors, verbose=True
    )

    assert cosmo == {"omega_c": 0.2, "omega_b": 0.05}
    assert firecrown == {"mass_mu": 3.0, "mass_sigma": 0.4}
    assert bounds == [[0.1, 0.4], [2.0, 4.0]]
    assert names == [
        ("cosmological_parameters", "omega_c"),
        ("firecrown_number_counts", "mass_mu"),
    ]
    assert ref_bounds == [[0.15, 0.25], [2.5, 3.5]]
    assert "Reference Bounds" in capsys.readouterr().out


def test_load_priors_accepts_missing_reference_bounds(tmp_path):
    priors = tmp_path / "priors.ini"
    priors.write_text(
        "[cosmological_parameters]\na = 0 1 2\nb = 2 3 4\n"
    )

    assert pipeline._load_priors_from_ini(priors)[-1] == [None, None]


def test_load_priors_rejects_bad_reference_bounds_and_too_few_sampled(tmp_path):
    invalid_ref = tmp_path / "invalid_ref.ini"
    invalid_ref.write_text(
        "[cosmological_parameters]\na = 0 1 2\nb = 2 3 4\na_ref_bounds = 1\n"
    )
    with pytest.raises(SystemExit):
        pipeline._load_priors_from_ini(invalid_ref)

    too_few = tmp_path / "too_few.ini"
    too_few.write_text("[cosmological_parameters]\na = 1\nb = 2 3 4\n")
    with pytest.raises(AssertionError, match="At least two parameters"):
        pipeline._load_priors_from_ini(too_few)


def test_make_loglike_wrapper_uses_registered_pipeline_and_errors_if_missing():
    class FakePipeline:
        def loglike(self, params):
            return sum(params)

    rank = 0
    previous = pipeline._PIPELINE_REGISTRY.get(rank)
    fake = FakePipeline()
    pipeline._PIPELINE_REGISTRY[rank] = fake
    try:
        assert pipeline.make_loglike_wrapper(fake)([1, 2]) == 3
        pipeline._PIPELINE_REGISTRY.pop(rank)
        with pytest.raises(RuntimeError, match="Pipeline not found"):
            pipeline.make_loglike_wrapper(fake)([1, 2])
    finally:
        if previous is not None:
            pipeline._PIPELINE_REGISTRY[rank] = previous


def test_pipeline_init_sets_configuration_and_registers_instance(monkeypatch, tmp_path):
    priors = tmp_path / "priors.ini"
    priors.write_text("unused")
    data_sacc_path = str(tmp_path / "clusters.sacc")
    monkeypatch.setenv("CLG_DATA", "previous.sacc")
    setup_data_paths = []
    parsed = (
        {"omega_c": 0.2},
        {"mass_mu": 1.0},
        [[0.1, 0.4], [0.5, 2.0]],
        [("cosmological_parameters", "omega_c"), ("firecrown_number_counts", "mass_mu")],
        [[0.15, 0.3], None],
    )
    monkeypatch.setattr(pipeline, "_load_priors_from_ini", lambda *args: parsed)
    monkeypatch.setattr(ClusterLikelihoodPipeline, "_setup_consistency", lambda self: None)
    monkeypatch.setattr(ClusterLikelihoodPipeline, "_setup_camb", lambda self, options: None)
    monkeypatch.setattr(
        ClusterLikelihoodPipeline,
        "_setup_likelihood",
        lambda self, source, options: setup_data_paths.append(pipeline.os.environ["CLG_DATA"]),
    )

    instance = ClusterLikelihoodPipeline(
        "~/cosmosis",
        str(priors),
        "source.py",
        data_sacc_path,
        camb_options={"mode": "test"},
        likelihood_options={"use_cluster_counts": False},
        verbose=True,
        modules_verbose=True,
    )

    assert instance.std_path.endswith("/cosmosis")
    assert instance.likelihood_source == "source.py"
    assert instance.bounds == parsed[2]
    assert instance.ref_bounds == parsed[4]
    assert instance.loglike_values == []
    assert pipeline.os.environ["CLG_DATA"] == data_sacc_path
    assert setup_data_paths == [data_sacc_path]
    assert pipeline._PIPELINE_REGISTRY[0] is instance


def test_get_param_names_supports_plain_latex_and_plot_labels():
    instance = _bare_pipeline()
    assert instance.get_param_names() == ["omega_c", "mass_distribution_mu0"]
    assert instance.get_param_names(use_latex=True) == [r"$\Omega_c$", r"$\mu_0$"]
    assert instance.get_param_names(use_latex=True, plot_safe=True) == [
        r"\Omega_c",
        r"\mu_0",
    ]


def test_load_module_loads_a_module_from_standard_library_path(tmp_path):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 42\n")
    instance = _bare_pipeline()
    instance.std_path = str(tmp_path)

    loaded = instance._load_module("module.py", "sample_module")

    assert loaded.VALUE == 42
    assert loaded.__name__ == "sample_module"


def test_setup_methods_build_expected_options(monkeypatch):
    instance = _bare_pipeline()
    calls = []

    class FakeModule:
        def setup(self, options):
            calls.append(options)
            return {"configured": True}

    modules = iter([FakeModule(), FakeModule()])
    monkeypatch.setattr(instance, "_load_module", lambda *args: next(modules))
    instance.modules_verbose = True
    instance._setup_consistency()
    assert calls[-1]["options", "verbose"] is True
    assert instance.cons_cfg == {"configured": True}

    instance._setup_camb({"lmax": 123, "verbose": True})
    assert calls[-1]["options", "lmax"] == 123
    assert calls[-1]["options", "verbose"] is True
    assert calls[-1]["options", "kmax"] == 10.0
    assert instance.camb_cfg == {"configured": True}


def test_setup_likelihood_applies_defaults_and_overrides(monkeypatch):
    instance = _bare_pipeline()
    captured = {}

    class FakeFirecrownLikelihood:
        def __init__(self, options):
            captured.update(options)

    monkeypatch.setattr(pipeline, "FirecrownLikelihood", FakeFirecrownLikelihood)
    instance._setup_likelihood("source.py", {"use_cluster_counts": False})

    assert captured["options", "likelihood_source"] == "source.py"
    assert captured["options", "sampling_parameters_sections"] == instance.FNC
    assert captured["options", "use_cluster_counts"] is False
    assert captured["options", "use_mean_deltasigma"] is True
    assert captured["options", "use_mean_log_mass"] is False


def test_make_block_and_block_from_params():
    instance = _bare_pipeline()
    block = instance.make_block(
        cosmo={"omega_c": 0.3},
        fc={"mass_distribution_mu1": 1.4},
    )
    assert block["cosmological_parameters", "omega_c"] == 0.3
    assert block["cosmological_parameters", "omega_b"] == 0.045
    assert block["firecrown_number_counts", "mass_distribution_mu0"] == 3.3
    assert block["firecrown_number_counts", "mass_distribution_mu1"] == 1.4

    block = instance.block_from_params([0.25, "3.5"])
    assert block["cosmological_parameters", "omega_c"] == 0.25
    assert block["firecrown_number_counts", "mass_distribution_mu0"] == 3.5
    with pytest.raises(ValueError, match="expected 2 parameters, got 1"):
        instance.block_from_params([0.25])


@pytest.mark.parametrize("value", [0.1, 0.5, 2.0, 4.0, 0.0, 4.1])
def test_check_bounds_rejects_boundary_and_out_of_range_values(value):
    instance = _bare_pipeline()
    params = [0.3, 3.0]
    if value in (0.1, 0.5, 0.0):
        params[0] = value
    else:
        params[1] = value

    with pytest.raises(ValueError):
        instance.check_bounds(params)


def test_check_bounds_accepts_strictly_in_range_values():
    _bare_pipeline().check_bounds([0.3, 3.0])


def test_run_executes_stages_in_order_and_returns_likelihood_value():
    instance = _bare_pipeline()
    calls = []

    class Stage:
        def __init__(self, name, return_value=0):
            self.name = name
            self.return_value = return_value

        def execute(self, block, *args):
            calls.append(self.name)
            if self.name == "likelihood":
                block["likelihoods", "firecrown_like"] = -12.5
            return self.return_value

    instance.consistency_mod = Stage("consistency")
    instance.camb_mod = Stage("camb")
    instance.firecrown_likelihood = Stage("likelihood")
    instance.cons_cfg = {}
    instance.camb_cfg = {}

    assert instance.run({}) == -12.5
    assert calls == ["consistency", "camb", "likelihood"]


@pytest.mark.parametrize(
    ("failed_stage", "message"),
    [
        ("consistency", "Consistency"),
        ("camb", "CAMB"),
        ("likelihood", "Likelihood"),
    ],
)
def test_run_raises_when_any_stage_fails(failed_stage, message):
    instance = _bare_pipeline()

    class Stage:
        def __init__(self, name):
            self.name = name

        def execute(self, block, *args):
            return int(self.name == failed_stage)

    instance.consistency_mod = Stage("consistency")
    instance.camb_mod = Stage("camb")
    instance.firecrown_likelihood = Stage("likelihood")
    instance.cons_cfg = {}
    instance.camb_cfg = {}

    with pytest.raises(RuntimeError, match=f"Stage {message} failed"):
        instance.run({})


def test_loglike_counts_success_and_value_errors_only(monkeypatch):
    instance = _bare_pipeline()
    monkeypatch.setattr(instance, "run", lambda block: -4.25)
    assert instance.loglike([0.3, 3.0]) == -4.25
    assert instance.loglike_call_count == 1
    assert instance.loglike_values == [-4.25]

    def fail(_block):
        raise ValueError("invalid point")

    monkeypatch.setattr(instance, "run", fail)
    assert instance.loglike([0.3, 3.0]) == -np.inf
    assert instance.loglike_error_count == 1
    assert math.isinf(instance.loglike_values[-1])

    monkeypatch.setattr(
        instance, "run", lambda block: (_ for _ in ()).throw(RuntimeError("pipeline broke"))
    )
    with pytest.raises(RuntimeError, match="pipeline broke"):
        instance.loglike([0.3, 3.0])


def test_loglike_prints_result_when_verbose(monkeypatch, capsys):
    instance = _bare_pipeline()
    instance.verbose = True
    monkeypatch.setattr(instance, "run", lambda block: -2.0)

    assert instance.loglike([0.3, 3.0]) == -2.0
    assert "Likelihood result" in capsys.readouterr().out


def test_print_loglike_counter_returns_counts(capsys):
    instance = _bare_pipeline()
    instance.loglike_call_count = 3
    instance.loglike_error_count = 2

    assert instance.print_loglike_counter() == (3, 2, 5)
    assert "Total loglike calls:                   5" in capsys.readouterr().out


def test_test_adds_delta_and_delegates_to_loglike(monkeypatch):
    instance = _bare_pipeline()
    captured = {}

    def loglike(params):
        captured["params"] = params
        return -1.0

    monkeypatch.setattr(instance, "loglike", loglike)
    assert instance.test(delta=0.1) == -1.0
    np.testing.assert_allclose(captured["params"], [0.32, 3.4])


def test_test_uses_all_sampled_parameter_centers_from_configured_priors(monkeypatch):
    class TestPipeline(ClusterLikelihoodPipeline):
        pass

    calls = {}
    monkeypatch.setattr(TestPipeline, "loglike", lambda self, params: calls.update(params=params) or 0)
    instance = TestPipeline.__new__(TestPipeline)
    priors_path = pipeline.os.path.join(
        pipeline.os.path.dirname(__file__),
        "..",
        "data",
        "priors_file.ini",
    )
    (
        instance.DEFAULT_COSMO,
        instance.DEFAULT_FC,
        instance.BOUNDS,
        instance.PARAM_NAMES,
        instance.ref_bounds,
    ) = pipeline._load_priors_from_ini(priors_path)

    assert instance.test() == 0
    assert len(calls["params"]) == len(instance.PARAM_NAMES)
    np.testing.assert_allclose(
        calls["params"],
        [
            instance.DEFAULT_COSMO[name]
            if section == instance.CP
            else instance.DEFAULT_FC[name]
            for section, name in instance.PARAM_NAMES
        ],
    )


def test_pickle_state_excludes_native_module_objects():
    instance = _bare_pipeline()
    for key in (
        "consistency_mod",
        "camb_mod",
        "likelihood_mod",
        "cons_cfg",
        "camb_cfg",
        "likelihood_cfg",
        "firecrown_likelihood",
    ):
        setattr(instance, key, object())

    state = instance.__getstate__()

    assert "bounds" in state
    assert not {
        "consistency_mod",
        "camb_mod",
        "likelihood_mod",
        "cons_cfg",
        "camb_cfg",
        "likelihood_cfg",
        "firecrown_likelihood",
    } & state.keys()


def test_unpickle_state_recreates_external_stages(monkeypatch):
    instance = _bare_pipeline()
    instance.likelihood_source = "likelihood.py"
    calls = []
    monkeypatch.setattr(instance, "_setup_consistency", lambda: calls.append("consistency"))
    monkeypatch.setattr(instance, "_setup_camb", lambda options: calls.append(("camb", options)))
    monkeypatch.setattr(
        instance,
        "_setup_likelihood",
        lambda source, options: calls.append(("likelihood", source, options)),
    )

    instance.__setstate__({"likelihood_source": "restored.py", "value": 42})

    assert instance.value == 42
    assert calls == [
        "consistency",
        ("camb", None),
        ("likelihood", "restored.py", None),
    ]
