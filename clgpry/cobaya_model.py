"""Build Cobaya models backed by a ClusterLikelihoodPipeline."""

import inspect
from typing import Dict, List, Optional, Sequence, Any

try:
    from cobaya.model import get_model
except ImportError:
    get_model = None

HAS_COBAYA = get_model is not None


_PIPELINES_BY_RANK = {}


def _mpi_rank() -> int:
    try:
        from mpi4py import MPI
    except ImportError:
        return 0
    return MPI.COMM_WORLD.Get_rank()


class _PipelineLikelihood:
    """Picklable Cobaya likelihood that resolves the rank-local pipeline."""

    def __init__(self, param_names: Sequence[str], rank: int):
        self.param_names = tuple(param_names)
        self.rank = rank
        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in self.param_names
            ]
        )

    def __call__(self, **params: float) -> float:
        try:
            pipeline = _PIPELINES_BY_RANK[self.rank]
        except KeyError as exc:
            raise RuntimeError(
                f"Pipeline not registered for MPI rank {self.rank}."
            ) from exc
        return pipeline.loglike([params[name] for name in self.param_names])


def build_cobaya_model_config(
    param_names: Sequence[str],
    bounds: Sequence[Sequence[float]],
    ref_bounds: Optional[Sequence[Optional[Sequence[float]]]] = None,
    labels: Optional[Sequence[str]] = None,
    likelihood=None,
) -> Dict[str, Any]:
    """Build Cobaya parameter, prior, and optional external-likelihood config."""
    if len(param_names) != len(bounds):
        raise ValueError(
            f"Parameter count mismatch: {len(param_names)} names vs {len(bounds)} bounds"
        )
    if len(set(param_names)) != len(param_names):
        raise ValueError("Cobaya parameter names must be unique.")
    if ref_bounds is not None and len(ref_bounds) != len(param_names):
        raise ValueError(
            f"Reference-bound count mismatch: {len(param_names)} names vs "
            f"{len(ref_bounds)} reference bounds"
        )
    if labels is not None and len(labels) != len(param_names):
        raise ValueError(
            f"Parameter-label count mismatch: {len(param_names)} names vs "
            f"{len(labels)} labels"
        )

    params = {}
    for index, name in enumerate(param_names):
        parameter = {
            "prior": {"min": bounds[index][0], "max": bounds[index][1]},
            "latex": labels[index] if labels is not None else name,
        }
        if ref_bounds is not None and ref_bounds[index] is not None:
            parameter["ref"] = {
                "dist": "uniform",
                "min": ref_bounds[index][0],
                "max": ref_bounds[index][1],
            }
        params[name] = parameter

    config = {"params": params}
    if likelihood is not None:
        config["likelihood"] = {"cluster_likelihood": {"external": likelihood}}
    return config


class CobayaModelWrapper:
    """Own a Cobaya Model whose external likelihood evaluates the pipeline."""

    def __init__(
        self,
        pipeline,
        param_names: Sequence[str],
        bounds: Sequence[Sequence[float]],
        ref_bounds: Optional[Sequence[Optional[Sequence[float]]]] = None,
        labels: Optional[Sequence[str]] = None,
    ):
        if get_model is None:
            raise ImportError("Cobaya is required for CobayaModelWrapper.")

        self.pipeline = pipeline
        self.param_names = list(param_names)
        self.bounds = [list(bound) for bound in bounds]
        self.ref_bounds = (
            None if ref_bounds is None else list(ref_bounds)
        )
        self.labels = None if labels is None else list(labels)

        self.rank = _mpi_rank()

        likelihood = _PipelineLikelihood(self.param_names, self.rank)
        config = build_cobaya_model_config(
            self.param_names,
            self.bounds,
            self.ref_bounds,
            self.labels,
            likelihood,
        )
        self.model = get_model(config)
        _PIPELINES_BY_RANK[self.rank] = pipeline
        self.param_dict_template = {name: name for name in self.param_names}

    def _cobaya_params_to_pipeline(self, cobaya_params: Dict[str, float]) -> List[float]:
        """Convert Cobaya's named parameters to the pipeline's ordered vector."""
        try:
            return [cobaya_params[name] for name in self.param_names]
        except KeyError as exc:
            raise KeyError(f"Missing parameter: {exc.args[0]}") from exc

    def _pipeline_params_to_cobaya(
        self, pipeline_params: Sequence[float]
    ) -> Dict[str, float]:
        """Convert the pipeline's ordered vector to Cobaya's named parameters."""
        if len(pipeline_params) != len(self.param_names):
            raise ValueError(
                f"Parameter count mismatch: {len(pipeline_params)} values vs "
                f"{len(self.param_names)} expected"
            )
        return dict(zip(self.param_names, pipeline_params))

    def loglike(self, params: Sequence[float]) -> float:
        """Evaluate the pipeline likelihood directly."""
        return self.pipeline.loglike(params)

    def logprior(self, params: Sequence[float]) -> float:
        """Evaluate the Cobaya prior."""
        if len(params) != len(self.bounds):
            raise ValueError(
                f"Parameter count mismatch: {len(params)} values vs "
                f"{len(self.bounds)} expected"
            )
        return self.model.prior.logp(params)

    def logpost(self, params: Sequence[float]) -> float:
        """Evaluate the Cobaya log-posterior."""
        return self.model.logpost(params)

    def get_cobaya_model(self):
        """Return the Cobaya Model used by GPry."""
        return self.model

    def get_param_names(self) -> List[str]:
        return list(self.param_names)

    def get_bounds(self):
        return self.bounds

    def get_ref_bounds(self):
        return self.ref_bounds

    def close(self):
        """Close the Cobaya model and release its likelihood components."""
        try:
            self.model.close()
        finally:
            if _PIPELINES_BY_RANK.get(self.rank) is self.pipeline:
                del _PIPELINES_BY_RANK[self.rank]
