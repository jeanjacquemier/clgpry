from typing import Optional, Sequence

from requests import options

import numpy as np
import time
import configparser

from gpry import Runner

try:
    from mpi4py import MPI

    HAS_MPI = True
except ImportError:
    HAS_MPI = False

from clgpry.pipeline import ClusterLikelihoodPipeline, make_loglike_wrapper
from clgpry.cobaya_model import CobayaModelWrapper, HAS_COBAYA



def _load_sampler_option_form_ini(sampler_ini_path: str) -> dict:
    """Load sampler options from INI file, specifically n_initial and max_initial.

    Reads the [grpy] section from the sampler INI configuration file and
    extracts the n_initial and max_initial parameters.

    Args:
        sampler_ini_path: Path to the sampler configuration INI file.

    Returns:
        dict: Dictionary containing 'n_initial' and 'max_initial' as integers.
              If either key is missing from the INI file, it will not be
              included in the returned dictionary.

    Raises:
        FileNotFoundError: If the sampler INI file does not exist.
        configparser.Error: If there's an error reading the INI file.
    """
    from pathlib import Path

    current_dir = Path.cwd()

    config = configparser.ConfigParser()
    config.read(sampler_ini_path)

    options = {}

    if config.has_section("grpy"):
        if config.has_option("grpy", "n_initial"):
            # Strip trailing commas and whitespace that might be in the INI file
            n_initial_str = config.get("grpy", "n_initial").strip().rstrip(",")
            options["n_initial"] = int(n_initial_str)

        if config.has_option("grpy", "max_initial"):
            # Strip trailing commas and whitespace that might be in the INI file
            max_initial_str = config.get("grpy", "max_initial").strip().rstrip(",")
            options["max_initial"] = int(max_initial_str)

        if config.has_option("grpy", "max_total"):
            # Strip trailing commas and whitespace that might be in the INI file
            max_total_str = config.get("grpy", "max_total").strip().rstrip(",")
            options["max_total"] = int(max_total_str)

        if config.has_option("grpy", "n_points_per_acq"):
            # Strip trailing commas and whitespace that might be in the INI file
            n_points_per_acq_str = config.get("grpy", "n_points_per_acq").strip().rstrip(",")
            options["n_points_per_acq"] = int(n_points_per_acq_str)

    print(f"INFO: Loaded sampler options from {sampler_ini_path}: {options}")
    return options


def build_cobaya_model_wrapper(
    pipe: ClusterLikelihoodPipeline,
    param_names: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    is_main: bool = False,
) -> CobayaModelWrapper:
    """Build a Cobaya Model backed by the pipeline likelihood.

    Args:
        pipe: The ClusterLikelihoodPipeline instance.
        param_names: Names of the sampled parameters, in pipeline order.
        labels: Optional parameter labels for GPry plots.
        is_main: Whether this is the main MPI rank (for logging).

    Returns:
        CobayaModelWrapper instance ready for use.

    Raises:
        ImportError: If cobaya is not installed.
    """
    if not HAS_COBAYA:
        raise ImportError(
            "cobaya is required to use build_cobaya_model_wrapper but is not installed. "
            "Install it with: pip install cobaya"
        )

    if is_main:
        print("INFO: Building cobaya Model wrapper for the pipeline...")

    cobaya_wrapper = CobayaModelWrapper(
        pipeline=pipe,
        param_names=param_names,
        bounds=pipe.bounds,
        ref_bounds=pipe.ref_bounds,
        labels=labels,
    )

    if is_main:
        print("INFO: Cobaya Model wrapper built successfully")

    return cobaya_wrapper


def exec_runner(
    std_path: str,
    priors_path: str,
    sampler_path: str,
    likelihood_source: str,
    data_sacc_path: str,
    is_main: bool,
    checkpoint: str,
    test_only: bool,
    parameters_mean: str=None,
    parameters_cov: str=None,    
    random_seed: int=None,
    modules_verbose: bool=False,
    use_cobaya: bool=False,
):
    """Execute GPry with the pipeline likelihood, optionally using Cobaya.
    Args:
        std_path: Path to the CosmoSIS standard library.
        priors_path: Path to the prior file.
        sampler_path: Path to the sampler INI configuration file.
        likelihood_source: Path or source identifier for Firecrown likelihood configuration.
        data_sacc_path: Full path name for sacc input data.
        is_main: Boolean indicating if this is the main MPI rank.
        checkpoint: Directory for Runner checkpoints.
        test_only: Boolean indicating if only a test run should be performed.
        parameters_mean: Path to the file containing the mean values of the parameters.
        parameters_cov: Path to the file containing the covariance matrix of the parameters.            
        random_seed: Optional integer seed for random number generation (default: None).
        modules_verbose: Boolean indicating if module verbosity should be enabled (default: False).
        use_cobaya: Whether to use a Cobaya model as the GPry likelihood.
    Returns:
        (runner, pipe, status, wall_time), or
        (runner, pipe, cobaya_wrapper, status, wall_time) when using Cobaya.
        Keep the Cobaya wrapper open through post-processing and close it afterwards.
    """
    if use_cobaya and not HAS_COBAYA:
        raise ImportError(
            "cobaya is required but not installed. Install with: pip install cobaya"
        )

    pipe = ClusterLikelihoodPipeline(
        std_path=std_path,
        priors_path=priors_path,
        likelihood_source=likelihood_source,
        data_sacc_path=data_sacc_path,
        camb_options=dict(verbose=modules_verbose),
        verbose=is_main,
        modules_verbose=modules_verbose,
    )

    options = _load_sampler_option_form_ini(sampler_path)
    if is_main:
        if use_cobaya:
            print("INFO: Using cobaya Model for likelihood management with GPry sampler")
        print(f"INFO: runner checkpoint: {checkpoint}")

    if parameters_mean and parameters_cov:
        mean = np.loadtxt(parameters_mean)
        cov = np.loadtxt(parameters_cov)
        initial_proposer={
            "meancov": {
                "mean": mean,
                "cov": cov,
            }
        }
    else:
        initial_proposer="reference"
    if is_main:
        print(f"INFO: Loaded sampler options: {options} {initial_proposer}")        

    cobaya_wrapper = None
    if use_cobaya:
        param_names = [name for _, name in pipe.PARAM_NAMES]
        labels = [pipe.LATEX_LABELS.get(name, name) for name in param_names]
        cobaya_wrapper = build_cobaya_model_wrapper(
            pipe, param_names, labels=labels, is_main=is_main
        )
        runner_args = (cobaya_wrapper.get_cobaya_model(),)
        runner_kwargs = {}
    else:
        runner_args = (make_loglike_wrapper(pipe), pipe.bounds)
        runner_kwargs = {
            "ref_bounds": pipe.ref_bounds,
            "params": pipe.get_param_names(use_latex=False, plot_safe=True),
        }

    if is_main or not use_cobaya:
        print(f"INFO: GPRy runner seed: {random_seed}")
    runner = Runner(
        *runner_args,
        **runner_kwargs,
        seed=random_seed,
        options=options,
        checkpoint=checkpoint,
        load_checkpoint="resume",
        initial_proposer=initial_proposer,
    )
    status = "success"
    t_start = time.perf_counter()
    try:
        if not test_only:
            runner.run()
        else:
            for i in range(2):
                pipe.test(delta=np.random.rand() / 1000)
    except Exception as e:
        status = f"error: {e!r}"
        print(f"GPry Runner error: {e!r}")
    finally:
        wall_time = time.perf_counter() - t_start

    return runner, pipe, status, wall_time

