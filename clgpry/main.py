import argparse
import pickle 
import os
import sys
import traceback
from datetime import datetime
from unittest import runner

from .pipeline import ClusterLikelihoodPipeline
from .runner import exec_runner, exec_runner_with_cobaya

from .benchmark import write_benchmark_file


def _run():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Run the GPry Runner pipeline with configurable parameters."
    )
    parser.add_argument(
        "--priors-path",
        type=str,
        help="Files for prior files (default: priors_file.ini)",
        required=True,
    )
    parser.add_argument(
        "--std-path",
        type=str,
        help="Path to the CosmoSIS standard library",
        default=os.environ.get("CSL_DIR", "/usr/local/cosmosis-standard"),
    )
    parser.add_argument(
        "--data-sacc-path",
        type=str,
        help="Full path name for sacc input data",
        required=True,
    )
    parser.add_argument(
        "--sampler-ini",
        type=str,
        help="Path or source identifier for sampler.ini configuration",
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="gpry_output",
        help="Directory for Runner checkpoints (default: output/intro)",
    )
    parser.add_argument(
        "--likelihood-source",
        type=str,
        default="likelihood_file.py",
        help="Path or source identifier for Firecrown likelihood configuration",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Optional integer seed for random number generation (default: None)",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Run a test of the likelihood evaluation without executing the full pipeline",
    )
    parser.add_argument(
        "--module-verbose",
        action="store_true",
        help="Enable verbose output from the modules (default: False)",
    )

    parser.add_argument(
        "--use-cobaya",
        action="store_true",
        help="Use Cobaya as the sampler instead of the default (default: False)"
    )
    parser.add_argument(
        "--parameter-mean",
        type=str,
        default=None,
        help="Path for Runner 'initialise proposer' parameters mean values saved into a numpy format",
    )
    parser.add_argument(
        "--parameter-cov",
        type=str,
        default=None,
        help="Path for Runner 'initialise proposer' parameters covariance values saved into a numpy format",
    )

    args = parser.parse_args()

    # The following code allows for running an MPI job or single-process execution
    try:
        from mpi4py import MPI
        rank = MPI.COMM_WORLD.Get_rank()
        size = MPI.COMM_WORLD.Get_size()
    except ImportError:
        rank, size = 0, 1
    is_main = rank == 0

    # FIXME: Fixing the seed to numpy and gpry::Runner does not produces reproducible results,
    #  because the likelihood evaluation is not deterministic 
    # (e.g. random numbers in the CAMB module).
    #  The seed is only used to initialize the GP surrogate model and the Monte Carlo sampler.
    # Futher investigation is needed to understand the source of non-determinism in the likelihood evaluation.
    if args.random_seed is not None:
        # Set the random seed for reproducibility
        import numpy as np
        np.random.seed(args.random_seed)

    sampler_source_abs = os.path.abspath(args.sampler_ini)
    priors_abs = os.path.abspath(args.priors_path)
    likelihood_source_abs = os.path.abspath(args.likelihood_source)
    data_sacc_path_abs = os.path.abspath(args.data_sacc_path)

    if is_main:
        print(f"Running GPry with {size} MPI process(es)")

    cobaya_wrapper = None

    # set up the GPRy Runner and execute the pipeline
    if args.use_cobaya:
        runner, pipe, cobaya_wrapper, status, wall_time = exec_runner_with_cobaya(
            std_path=args.std_path,
            priors_path=priors_abs,
            sampler_path=sampler_source_abs,
            likelihood_source=likelihood_source_abs,
            data_sacc_path=data_sacc_path_abs,
            is_main=is_main,
            checkpoint=args.checkpoint,
            test_only=args.test_only,
            parameters_mean = args.parameter_mean,
            parameters_cov = args.parameter_cov,            
            random_seed=args.random_seed,
            modules_verbose=args.module_verbose,
        )

        print(f"\nRun Status: {status}")
        print(f"Wall Time: {wall_time:.2f} seconds")

    else:
        runner, pipe, status, wall_time = exec_runner(
            std_path=args.std_path,
            priors_path=priors_abs,
            sampler_path=sampler_source_abs,
            likelihood_source=likelihood_source_abs,
            data_sacc_path=data_sacc_path_abs,
            is_main=is_main,
            checkpoint=args.checkpoint,
            test_only=args.test_only,
            parameters_mean = args.parameter_mean,
            parameters_cov = args.parameter_cov,            
            random_seed=args.random_seed,
            modules_verbose=args.module_verbose,
        )
    try:
        print(f"is_main: {is_main}")
        if is_main:
            write_benchmark_file("./", args, size, status, wall_time, pipe)

        if is_main and not args.test_only:
            #Finally, get the final parameters inference values from the trained Gaussian Process and save them to a file.
            mc_samples = runner.generate_mc_sample()     
            samples = runner.last_mc_samples(as_pandas=True)    
            with open('mc_sample.pkl', 'wb') as outp:
                pickle.dump(mc_samples, outp, pickle.HIGHEST_PROTOCOL)
            samples.to_pickle('samples.pkl')    

        # The Runner.generate_mc_sample() method from the GPry library allows for
        # running a Monte Carlo sampler directly on the trained surrogate model.
        # It is MPI-collective, so every rank must call it.
        if not args.test_only:
            for step in (runner.plot_progress, runner.plot_mc):
                try:
                    step()
                except Exception as e:
                    print(f"runner.{step.__name__} error on rank {rank}: {e!r}")
    finally:
        if cobaya_wrapper is not None:
            cobaya_wrapper.close()

    # All ranks leave together; mpi4py finalizes MPI at interpreter exit.
    if size > 1:
        MPI.COMM_WORLD.Barrier()


def main():
    """Run the pipeline; on any failure on any rank, abort the whole MPI job."""
    try:
        _run()
    except SystemExit as e:
        # argparse errors / explicit exits: only abort if non-zero
        if e.code not in (0, None):
            _abort_all()
        raise
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        _abort_all()
        raise


def _abort_all():
    try:
        from mpi4py import MPI
    except ImportError:
        return
    if MPI.COMM_WORLD.Get_size() > 1:
        MPI.COMM_WORLD.Abort(1)


if __name__ == "__main__":
    main()
