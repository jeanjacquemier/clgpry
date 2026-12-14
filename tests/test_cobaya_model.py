import pickle
from unittest.mock import Mock

import numpy as np
import pytest

from clgpry.cobaya_model import (
    HAS_COBAYA,
    CobayaModelWrapper,
    build_cobaya_model_config,
)


def test_build_cobaya_model_config_defines_named_priors_and_labels():
    config = build_cobaya_model_config(
        ["omega_b", "sigma_8"],
        [[0.04, 0.06], [0.7, 0.9]],
        [[0.047, 0.051], None],
        [r"\Omega_b", r"\sigma_8"],
    )

    assert config["params"]["omega_b"]["prior"] == {"min": 0.04, "max": 0.06}
    assert config["params"]["omega_b"]["ref"] == {
        "dist": "uniform",
        "min": 0.047,
        "max": 0.051,
    }
    assert config["params"]["omega_b"]["latex"] == r"\Omega_b"
    assert "ref" not in config["params"]["sigma_8"]


@pytest.mark.parametrize(
    ("param_names", "bounds", "ref_bounds", "labels"),
    [
        (["x"], [[0.0, 1.0], [1.0, 2.0]], None, None),
        (["x"], [[0.0, 1.0]], [[0.2, 0.8], [1.0, 2.0]], None),
        (["x"], [[0.0, 1.0]], None, ["x", "y"]),
        (["x", "x"], [[0.0, 1.0], [1.0, 2.0]], None, None),
    ],
)
def test_build_cobaya_model_config_rejects_mismatched_inputs(
    param_names, bounds, ref_bounds, labels
):
    with pytest.raises(ValueError):
        build_cobaya_model_config(param_names, bounds, ref_bounds, labels)


@pytest.fixture
def mock_pipeline():
    pipeline = Mock()
    pipeline.loglike = Mock(return_value=-1.5)
    return pipeline


@pytest.fixture
def model_wrapper(mock_pipeline):
    if not HAS_COBAYA:
        pytest.skip("Cobaya is not installed")
    wrapper = CobayaModelWrapper(
        mock_pipeline,
        ["omega_b", "omega_m"],
        [[0.04, 0.06], [0.2, 0.5]],
        [[0.047, 0.051], None],
        [r"\Omega_b", r"\Omega_m"],
    )
    yield wrapper
    wrapper.close()


def test_wrapper_builds_genuine_cobaya_model(model_wrapper):
    from cobaya.model import Model

    model = model_wrapper.get_cobaya_model()

    assert isinstance(model, Model)
    assert not callable(model)
    assert list(model.parameterization.sampled_params()) == ["omega_b", "omega_m"]
    np.testing.assert_allclose(
        model.prior.bounds(confidence_for_unbounded=0.99995),
        [[0.04, 0.06], [0.2, 0.5]],
    )
    reference = model.prior.reference(
        max_tries=np.inf,
        ignore_fixed=True,
        warn_if_no_ref=False,
        random_state=np.random.default_rng(42),
    )
    assert 0.047 <= reference[0] <= 0.051


def test_cobaya_model_likelihood_calls_pipeline_in_parameter_order(
    model_wrapper, mock_pipeline
):
    loglike, _ = model_wrapper.get_cobaya_model().loglike([0.05, 0.3])

    assert loglike == -1.5
    mock_pipeline.loglike.assert_called_once_with([0.05, 0.3])


def test_cobaya_likelihood_callback_is_checkpoint_pickleable(model_wrapper):
    likelihood = model_wrapper.get_cobaya_model().info()["likelihood"][
        "cluster_likelihood"
    ]["external"]

    assert pickle.loads(pickle.dumps(likelihood)).param_names == (
        "omega_b",
        "omega_m",
    )


def test_wrapper_conversion_and_prior_helpers(model_wrapper, mock_pipeline):
    assert model_wrapper._pipeline_params_to_cobaya([0.05, 0.3]) == {
        "omega_b": 0.05,
        "omega_m": 0.3,
    }
    assert model_wrapper._cobaya_params_to_pipeline(
        {"omega_m": 0.3, "omega_b": 0.05}
    ) == [0.05, 0.3]
    assert model_wrapper.logprior([0.05, 0.3]) == pytest.approx(
        model_wrapper.get_cobaya_model().prior.logp([0.05, 0.3])
    )
    assert np.isneginf(model_wrapper.logprior([0.07, 0.3]))
    with pytest.raises(ValueError, match="Parameter count mismatch"):
        model_wrapper._pipeline_params_to_cobaya([0.05])
    mock_pipeline.loglike.assert_not_called()


def test_model_likelihood_raises_if_rank_pipeline_is_unavailable(model_wrapper):
    from clgpry import cobaya_model

    pipeline = cobaya_model._PIPELINES_BY_RANK.pop(model_wrapper.rank)
    try:
        likelihood = model_wrapper.get_cobaya_model().info()["likelihood"][
            "cluster_likelihood"
        ]["external"]
        with pytest.raises(RuntimeError, match="Pipeline not registered"):
            likelihood(omega_b=0.05, omega_m=0.3)
    finally:
        cobaya_model._PIPELINES_BY_RANK[model_wrapper.rank] = pipeline
