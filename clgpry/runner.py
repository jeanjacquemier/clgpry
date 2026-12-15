from typing import Optional, Sequence

from requests import options

from clgpry.pipeline import ClusterLikelihoodPipeline, make_loglike_wrapper
from clgpry.cobaya_model import CobayaModelWrapper, HAS_COBAYA
import numpy as np
import time
import configparser

from gpry import Runner

from .plot import save_loglike_histogram

try:
    from mpi4py import MPI

    HAS_MPI = True
except ImportError:
    HAS_MPI = False

"""
  options={
        "n_initial": 30,        # initial samples drawn before the active-learning loop starts
        "max_initial": 1000,     # cap on the initial-sampling stage if the points are not "finite" enough
    },

n_initial : Nn_initial : Number of finite initial truth evaluations before starting the BO loop (default: 3 * number of dimensions)
max_initial : Maximum number of truth evaluations at initialization. If it is reached before n_initial finite points have been found, the run will fail. To avoid that, try decreasing the volume of your prior (default: 30 * (number of dimensions)**1.5).
max_total : Maximum number of attempted sampling points before the run stops. This is useful if you e.g. want to restrict the maximum computation resources (default: 70 * (number of dimensions)**1.5 or max_initial, whichever is largest).
max_finite : Maximum number of sampling points accepted into the GP training set before the run stops. This might be useful if you use the DontConverge convergence criterion, specifying exactly how many points you want to have in your GP. If you set this limit by hand and find that it is easily saturated, try decreasing the volume of your prior (default: max_total).
n_points_per_acq : Number of points which are aquired with Kriging believer for every acquisition step. It will be adjusted within a 20% tolerance to match a multiple of the number of parallel processes (default: number of dimensions).
fit_full_every : Number of iterations between full GP hyperparameters fits, including several restarts of the optimiser. Pass ‘np.inf’ or a large number to never refit with restarts (default : 2 * sqrt(number of dimensions)).
fit_simple_every : Similar to fit_full_every, but with a single optimiser run from the last optimum hyperparameters. Overridden by fit_full_every where it matches its periodicity. Pass np.inf or a large number to never refit from last optimum (default : 1, i.e. every iteration).e points have been found, the run will fail. To avoid that, try decreasing the volume of your prior (default: 30 * (number of dimensions)**1.5).
max_total : Maximum number of attempted sampling points before the run stops. This is useful if you e.g. want to restrict the maximum computation resources (default: 70 * (number of dimensions)**1.5 or max_initial, whichever is largest).
max_finite : Maximum number of sampling points accepted into the GP training set before the run stops. This might be useful if you use the DontConverge convergence criterion, specifying exactly how many points you want to have in your GP. If you set this limit by hand and find that it is easily saturated, try decreasing the volume of your prior (default: max_total).
n_points_per_acq : Number of points which are aquired with Kriging believer for every acquisition step. It will be adjusted within a 20% tolerance to match a multiple of the number of parallel processes (default: number of dimensions).
fit_full_every : Number of iterations between full GP hyperparameters fits, including several restarts of the optimiser. Pass ‘np.inf’ or a large number to never refit with restarts (default : 2 * sqrt(number of dimensions)).
fit_simple_every : Similar to fit_full_every, but with a single optimiser run from the last optimum hyperparameters. Overridden by fit_full_every where it matches its periodicity. Pass np.inf or a large number to never refit from last optimum (default : 1, i.e. every iteration).umber of finite initial truth evaluations before starting the BO loop (default: 3 * number of dimensions)

runner = Runner(
    logLkl,
    bounds,
    options={
        # If there is multimodality, we are more likely to be
        # exploring simultaneously a couple of interesting areas
        # so we can evaluate more points per iteration
        "n_points_per_acq": "2d",
        # We will probably need more training samples than default
        # to represent a complicated posterior surface
        "max_total": 400},
    surrogate={
        "regressor": {
            # We want to adapt hyperparameters more often, to make
            # it more likely to converge earlier
            "n_restarts_optimizer": 20}},
    gp_acquisition={
        "NORA": {
            # We want to make the acquisition function more
            # exploratory (higher zeta_scaling)
            "acq_func": {"LogExp": {"zeta_scaling": 1.1}},
            # We want to re-run the nested sampler exploration as
            # often as possible, because we expect frequent changes
            "mc_every": 1}},
    convergence_criterion={
        # We want to make the CorrectCounter criterion necessary,
        # not just sufficient, so that it detects when a new region
        # is being explored. But we can also relax it a bit.
        "CorrectCounter": {"policy": "n", "reltol": 0.05, "abstol": "0.05s"},
        "GaussianKL": {"policy": "n"},
        "TrainAlignment": {"policy": "n"},},
    mc={
        # In the final MC run, we want more live points for a
        # better exploration of all the modes
        "nested": {"nlive": "100d"}},
    # Just for diagnostics. It will severely slow down the run if uncommented
    # plots={
    #     # Let's do a corner plot per iteration
    #     "corner": True, "timing": False, "convergence": False,
    #     "trace": False, "slices": False, "ext": "png"},
    checkpoint=checkpoint,
    load_checkpoint="overwrite")
"""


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
    random_seed: int = None,
    modules_verbose: bool = False,
):
    """Execute the GPry runner with the likelihood and bounds from the pipeline.
    Args:
        std_path: Path to the CosmoSIS standard library.
        priors_path: Path to the prior file.
        sampler_path: Path to the sampler INI configuration file.
        likelihood_source: Path or source identifier for Firecrown likelihood configuration.
        data_sacc_path: Full path name for sacc input data.
        is_main: Boolean indicating if this is the main MPI rank.
        checkpoint: Directory for Runner checkpoints.
        test_only: Boolean indicating if only a test run should be performed.
        random_seed: Optional integer seed for random number generation (default: None).
        modules_verbose: Boolean indicating if module verbosity should be enabled (default: False).
    Returns:
        runner: Instance of the GPry Runner.
        pipe: Instance of the ClusterLikelihoodPipeline.
        status: Status of the run (e.g., "success" or "error").
        wall_time: Wall clock time taken for the run.
    """
    # Runner detects MPI by itself: no explicit MPI code needed here.

    # Every rank builds its own pipeline: each process evaluates the
    # likelihood for the points it is assigned, so each needs its own
    # Consistency/CAMB/Firecrown instances. Only rank 0 should be chatty.

    pipe = ClusterLikelihoodPipeline(
        std_path=std_path,
        priors_path=priors_path,
        likelihood_source=likelihood_source,
        data_sacc_path=data_sacc_path,
        camb_options=dict(
            verbose=modules_verbose
        ),  # Disable CAMB verbosity for all ranks
        verbose=is_main,
        modules_verbose=modules_verbose,
    )

    options = _load_sampler_option_form_ini(sampler_path)

    if is_main:
        # Load sampler options from the INI file
        print(f"INFO: Loaded sampler options: {options}")
        print(f"INFO: runner checkpoint: {checkpoint}")

    options = _load_sampler_option_form_ini(sampler_path)
    params_name = pipe.get_param_names(use_latex=False, plot_safe=True)

    # Use a module-level wrapper function for loglike that can be pickled
    # (bound methods keep references to the whole pipeline including SWIG objects)
    loglike_wrapper = make_loglike_wrapper(pipe)

    print(f"INFO: GPRy runner seed: {random_seed}")
    runner = Runner(
        loglike_wrapper,
        pipe.bounds,
        ref_bounds=pipe.ref_bounds,  # Example reference bounds; adjust as needed
        params=params_name,
        seed=random_seed,
        options=options,
        checkpoint=checkpoint,
        load_checkpoint="resume",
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

        # Gather loglike_values from all MPI processes
        if HAS_MPI:
            comm = MPI.COMM_WORLD
            rank = comm.Get_rank()
            size = comm.Get_size()

            # Convert local values to numpy array
            local_values = np.array(pipe.loglike_values)

            if size > 1:
                # Gather arrays of potentially different lengths
                # First, gather the sizes
                local_size = len(local_values)
                sizes = comm.gather(local_size, root=0)

                if rank == 0:
                    # Main process: prepare to receive data
                    all_values = []

                    # Receive from all processes
                    for src_rank in range(size):
                        if src_rank == 0:
                            all_values.extend(local_values)
                        else:
                            received = comm.recv(source=src_rank)
                            all_values.extend(received)

                    values_array = np.array(all_values)
                    pipe.print_loglike_counter()
                    with open("loglike_values.npy", "wb") as f:
                        np.save(f, values_array)
                else:
                    # Non-main processes: send their values
                    comm.send(local_values.tolist(), dest=0)
            else:
                # Single process: just save locally
                if rank == 0:
                    values_array = local_values
                    pipe.print_loglike_counter()
                    with open("loglike_values.npy", "wb") as f:
                        np.save(f, values_array)
        else:
            # No MPI: just save values from this process
            values_array = np.array(pipe.loglike_values)
            pipe.print_loglike_counter()
            with open("loglike_values.npy", "wb") as f:
                np.save(f, values_array)

    return runner, pipe, status, wall_time


def exec_runner_with_cobaya(
    std_path: str,
    priors_path: str,
    sampler_path: str,
    likelihood_source: str,
    data_sacc_path: str,
    is_main: bool,
    checkpoint: str,
    parameters_mean: str ,
    parameters_cov: str,
    test_only: bool,
    random_seed: int = None,
    modules_verbose: bool = False,
):
    """Execute GPry runner using cobaya's Model class for likelihood management.

    This function integrates cobaya's Model class for better parameter and
    likelihood management while still using GPry as the sampling algorithm.

    Args:
        std_path: Path to the CosmoSIS standard library.
        priors_path: Path to the prior file.
        sampler_path: Path to the sampler INI configuration file.
        likelihood_source: Path or source identifier for Firecrown likelihood.
        data_sacc_path: Full path name for sacc input data.
        is_main: Boolean indicating if this is the main MPI rank.
        checkpoint: Directory for Runner checkpoints.
        parameters_mean: Path for Runner 'initialise proposer' parameters mean values (numpy format).
        parameters_cov: Path for Runner 'initialise proposer' parameters covariance values (numpy format).
        test_only: Boolean indicating if only a test run should be performed.
        random_seed: Optional integer seed for random number generation.
        modules_verbose: Boolean indicating if module verbosity should be enabled.

    Returns:
        Tuple of (runner, pipe, cobaya_wrapper, status, wall_time):
            - runner: Instance of the GPry Runner.
            - pipe: Instance of the ClusterLikelihoodPipeline.
            - cobaya_wrapper: CobayaModelWrapper instance.
            - status: Status of the run (e.g., "success" or "error").
            - wall_time: Wall clock time taken for the run.

    Raises:
        ImportError: If cobaya is not installed.
    """
    if not HAS_COBAYA:
        raise ImportError(
            "cobaya is required but not installed. Install with: pip install cobaya"
        )

    # Initialize pipeline
    pipe = ClusterLikelihoodPipeline(
        std_path=std_path,
        priors_path=priors_path,
        likelihood_source=likelihood_source,
        data_sacc_path=data_sacc_path,
        camb_options=dict(verbose=modules_verbose),
        verbose=is_main,
        modules_verbose=modules_verbose,
    )

    if is_main:
        print("INFO: Using cobaya Model for likelihood management with GPry sampler")

    # Load sampler options
    options = _load_sampler_option_form_ini(sampler_path)
    if is_main:
        print(f"INFO: runner checkpoint: {checkpoint}")

    param_names = [name for _, name in pipe.PARAM_NAMES]
    labels = [
        pipe.LATEX_LABELS.get(name, name)
        for name in param_names
    ]

    # Build cobaya model wrapper
    cobaya_wrapper = build_cobaya_model_wrapper(
        pipe, param_names, labels=labels, is_main=is_main
    )

    if is_main:
        print(f"INFO: GPRy runner seed: {random_seed}")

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
    

    # GPry recognizes a Cobaya Model and reads its likelihood and priors.
    runner = Runner(
        cobaya_wrapper.get_cobaya_model(),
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

        # Gather loglike_values from all MPI processes
        if HAS_MPI:
            comm = MPI.COMM_WORLD
            rank = comm.Get_rank()
            size = comm.Get_size()

            local_values = np.array(pipe.loglike_values)

            if size > 1:
                local_size = len(local_values)
                sizes = comm.gather(local_size, root=0)

                if rank == 0:
                    all_values = []
                    for src_rank in range(size):
                        if src_rank == 0:
                            all_values.extend(local_values)
                        else:
                            received = comm.recv(source=src_rank)
                            all_values.extend(received)

                    values_array = np.array(all_values)
                    pipe.print_loglike_counter()
                    with open("loglike_values.npy", "wb") as f:
                        np.save(f, values_array)
                else:
                    comm.send(local_values.tolist(), dest=0)
            else:
                if rank == 0:
                    values_array = local_values
                    pipe.print_loglike_counter()
                    with open("loglike_values.npy", "wb") as f:
                        np.save(f, values_array)
        else:
            values_array = np.array(pipe.loglike_values)
            pipe.print_loglike_counter()
            with open("loglike_values.npy", "wb") as f:
                np.save(f, values_array)

    return runner, pipe, cobaya_wrapper, status, wall_time
