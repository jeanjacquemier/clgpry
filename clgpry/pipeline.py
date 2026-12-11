import os

# One MPI process = one core. Without this, CAMB/numpy (OpenMP/BLAS) spawn
# extra threads in every rank and oversubscribe the node.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import sys
import importlib.util
import configparser

import numpy as np


from cosmosis.datablock import DataBlock, option_section
from firecrown.connector.cosmosis.likelihood import FirecrownLikelihood

# Global registry to hold pipeline MPI instances for access after checkpoint reload
_PIPELINE_REGISTRY = {}


def make_loglike_wrapper(pipeline):
    """Create a picklable loglike wrapper function.

    Returns a module-level function that can be pickled (unlike bound methods).
    The pipeline instance is registered globally so the function can access it
    after unpickling from a checkpoint.

    Args:
        pipeline: The ClusterLikelihoodPipeline instance.

    Returns:
        A picklable function that evaluates the likelihood.
    """
    try:
        from mpi4py import MPI

        rank = MPI.COMM_WORLD.Get_rank()
    except (ImportError, AttributeError):
        rank = 0

    def _module_level_loglike(params):
        """Evaluate likelihood using the globally-registered pipeline."""
        if rank not in _PIPELINE_REGISTRY:
            raise RuntimeError(
                f"Pipeline not found in registry for rank {rank}. "
                "This may happen after checkpoint reload. "
                "Ensure pipeline is properly initialized."
            )
        return _PIPELINE_REGISTRY[rank].loglike(params)

    return _module_level_loglike


def _load_priors_from_ini(ini_path, verbose=False):
    """Load cosmological and firecrown parameters from priors INI file.

    Args:
        ini_path: Path to the priors INI file.
        verbose: Whether to print loaded parameters.

    Returns:
        Tuple of (default_cosmo_dict, default_fc_dict, bounds_list, param_names_list, ref_bounds_dict)
        where ref_bounds_dict maps parameter names to [min, max] reference bounds, or None if not defined.
    """
    config = configparser.ConfigParser()
    config.read(ini_path)

    default_cosmo = {}
    default_fc = {}
    param_names = []
    bounds = []
    ref_bounds = []  # List of [min, max] or None for each parameter

    # Parse cosmological_parameters section
    if "cosmological_parameters" in config:
        for key, value in config["cosmological_parameters"].items():
            # Skip ref_bounds entries in this pass
            if key.endswith("_ref_bounds"):
                continue
            parts = value.split()
            if len(parts) == 1:
                # Fixed parameter
                default_cosmo[key] = float(parts[0])
            elif len(parts) == 3:
                # Sampled parameter: min central max
                default_cosmo[key] = float(parts[1])
                param_names.append(("cosmological_parameters", key))
                bounds.append([float(parts[0]), float(parts[2])])

    # Parse firecrown_number_counts section
    if "firecrown_number_counts" in config:
        for key, value in config["firecrown_number_counts"].items():
            # Skip ref_bounds entries in this pass
            if key.endswith("_ref_bounds"):
                continue
            parts = value.split()
            if len(parts) == 1:
                # Fixed parameter
                default_fc[key] = float(parts[0])
            elif len(parts) == 3:
                # Sampled parameter: min central max
                default_fc[key] = float(parts[1])
                param_names.append(("firecrown_number_counts", key))
                bounds.append([float(parts[0]), float(parts[2])])

    # Extract ref_bounds for sampled parameters
    for section_name, param_name in param_names:
        ref_bounds_key = f"{param_name}_ref_bounds"
        if config.has_option(section_name, ref_bounds_key):
            value = config.get(section_name, ref_bounds_key).strip()
            parts = value.split()
            if len(parts) == 2:
                ref_bounds.append([float(parts[0]), float(parts[1])])
            else:
                print(
                    f"ERROR: {param_name} -> ref_bounds must have exactly two values (min max)."
                )
                sys.exit(1)
        else:
            ref_bounds.append(None)

    assert len(bounds) == len(
        ref_bounds
    ), "Mismatch between number of bounds and reference bounds."
    assert len(bounds) > 1, "At least two parameters need to be NOT fixed."

    if verbose:
        print("\n========== GPRy Bounds ===========")
        print(f"There are {len(bounds)} bounds defined:")
        for param, bound in zip(param_names, bounds):
            print(f"INFO: {param} = {bound}")
        print("\n========== Reference Bounds ===========")
        for param_name, ref_bound in zip(param_names, ref_bounds):
            print(f"INFO: {param_name}: {ref_bound}")

    return default_cosmo, default_fc, bounds, param_names, ref_bounds


class ClusterLikelihoodPipeline:
    """Run Consistency, CAMB, and Firecrown as a sampled likelihood.

    The three modules are initialized once. A fresh DataBlock is created for
    each evaluation because DataBlocks are write-once and cannot be reused.

    Args:
        std_path: Path to the CosmoSIS standard library.
        camb_options: Optional CAMB configuration values overriding defaults.
        likelihood_options: Optional likelihood configuration values
            overriding defaults.
        data_sacc_path: Full path name for sacc input data.
        verbose: Whether to print stage and likelihood progress.
    """

    CP = "cosmological_parameters"
    FNC = "firecrown_number_counts"

    # LaTeX labels for parameter names
    LATEX_LABELS = {
        "omega_c": r"$\Omega_c$",
        "sigma_8": r"$\sigma_8$",
        "omega_b": r"$\Omega_b$",
        "h0": r"$h_0$",
        "n_s": r"$n_s$",
        "tau": r"$\tau$",
        "w": r"$w$",
        "wa": r"$w_a$",
        "omega_k": r"$\Omega_k$",
        "mass_distribution_mu0": r"$\mu_0$",
        "mass_distribution_mu1": r"$\mu_1$",
        "mass_distribution_mu2": r"$\mu_2$",
        "mass_distribution_sigma0": r"$\sigma_0$",
        "mass_distribution_sigma1": r"$\sigma_1$",
        "mass_distribution_sigma2": r"$\sigma_2$",
        "cluster_theory_cluster_concentration": "Concentration",
        "completeness_a_n": r"$a_n$",
        "completeness_b_n": r"$b_n$",
        "completeness_a_logm_piv": r"$a_{logM}^{piv}$",
        "completeness_b_logm_piv": r"$b_{logM}^{piv}$",
    }

    # Plot-safe labels (compatible with GPRy plot_mc method)
    PLOT_LABELS = {
        "omega_c": r"\Omega_c",
        "sigma_8": r"\sigma_8",
        "omega_b": r"\Omega_b",
        "h0": r"h_0",
        "n_s": r"n_s",
        "tau": r"\tau",
        "w": r"w",
        "wa": r"w_a",
        "omega_k": r"\Omega_k",
        "mass_distribution_mu0": r"\mu_0",
        "mass_distribution_mu1": r"\mu_1",
        "mass_distribution_mu2": r"\mu_2",
        "mass_distribution_sigma0": r"\sigma_0",
        "mass_distribution_sigma1": r"\sigma_1",
        "mass_distribution_sigma2": r"\sigma_2",
        "cluster_theory_cluster_concentration": "Concentration",
        "completeness_a_n": r"a_n",
        "completeness_b_n": r"b_n",
        "completeness_a_logm_piv": r"a_{logM}^{piv}",
        "completeness_b_logm_piv": r"b_{logM}^{piv}",
    }

    def __init__(
        self,
        std_path,
        priors_path,
        likelihood_source,
        data_sacc_path,
        camb_options=None,
        likelihood_options=None,
        verbose=False,
        modules_verbose=False,
    ):
        """Initialize the pipeline modules and likelihood configuration.

        Args:
            std_path: Path to the CosmoSIS standard library.
            camb_options: Optional CAMB configuration overrides.
            likelihood_source: Path or source identifier for Firecrown likelihood configuration.
            data_sacc_path: Full path name for sacc input data.
            likelihood_options: Optional Firecrown likelihood configuration
                overrides.
            verbose: Whether to print progress during evaluations.
            modules_verbose: Whether to print verbose output from the modules.
        """
        self.std_path = os.path.expanduser(std_path)
        self.verbose = verbose

        # Load parameters from priors file
        (
            self.DEFAULT_COSMO,
            self.DEFAULT_FC,
            self.BOUNDS,
            self.PARAM_NAMES,
            self.REF_BOUNDS,
        ) = _load_priors_from_ini(priors_path, verbose)

        self.bounds = [list(b) for b in self.BOUNDS]
        self.ref_bounds = self.REF_BOUNDS
        self.loglike_call_count = 0
        self.loglike_error_count = 0
        self.loglike_values = []
        self.likelihood_source = likelihood_source
        self.modules_verbose = modules_verbose

        # This environment variable is used by the Firecrown likelihood to locate the input data file.
        os.environ["CLG_DATA"] = data_sacc_path

        self._setup_consistency()
        self._setup_camb(camb_options)
        self._setup_likelihood(likelihood_source, likelihood_options)

        # Register this pipeline instance so it can be accessed by module-level loglike function

        rank = 0
        try:
            from mpi4py import MPI

            rank = MPI.COMM_WORLD.Get_rank()
        except (ImportError, AttributeError):
            print("INFO:MPI not available, running in single-process mode.")
            rank = 0
        _PIPELINE_REGISTRY[rank] = self

    def get_param_names(self, use_latex=False, plot_safe=False):
        """Extract parameter names from PARAM_NAMES tuples.

        Args:
            use_latex: If True, replace parameter names with LaTeX labels
                (with $ delimiters for matplotlib).
            plot_safe: If True, replace parameter names with plot-safe labels
                (LaTeX without $ delimiters, compatible with GPRy plot_mc).
                Takes precedence over use_latex if both are True.

        Returns:
            List of parameter names (second element of each PARAM_NAMES tuple).
            If use_latex=True, names are replaced with LaTeX labels formatted
            for matplotlib: ['$\\Omega_c$', '$\\sigma_8$', ...]
            If plot_safe=True, names are replaced with plot-safe labels
            compatible with GPRy: ['\\Omega_c', '\\sigma_8', ...]
            Otherwise, returns plain parameter names.

        Example:
            >>> pipe = ClusterLikelihoodPipeline(...)

            # Plain parameter names
            >>> names = pipe.get_param_names()
            >>> names
            ['omega_c', 'sigma_8', 'mass_distribution_mu0', ...]

            # LaTeX labels for matplotlib
            >>> latex_names = pipe.get_param_names(use_latex=True)
            >>> latex_names
            ['$\\Omega_c$', '$\\sigma_8$', '$\\mu_0$', ...]

            # Plot-safe labels for GPRy plot_mc
            >>> plot_names = pipe.get_param_names(plot_safe=True)
            >>> plot_names
            ['\\Omega_c', '\\sigma_8', '\\mu_0', ...]
        """
        param_names = [name for section, name in self.PARAM_NAMES]

        if plot_safe:
            param_names = [
                ClusterLikelihoodPipeline.PLOT_LABELS.get(name, name)
                for name in param_names
            ]
        elif use_latex:
            param_names = [
                ClusterLikelihoodPipeline.LATEX_LABELS.get(name, name)
                for name in param_names
            ]
        return param_names

    # ------------------------------------------------------------------ setup
    def _load_module(self, relpath, name):
        """Load a standard-library module interface from a file path.

        Args:
            relpath: Module path relative to the standard-library directory.
            name: Name to assign to the loaded module.

        Returns:
            The loaded Python module.
        """
        path = os.path.join(self.std_path, relpath)
        sys.path.insert(0, os.path.dirname(path))  # for sibling imports
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _setup_consistency(self):
        """Load and configure the CosmoSIS consistency module."""
        self.consistency_mod = self._load_module(
            "utility/consistency/consistency_interface.py", "consistency_interface"
        )
        opts = DataBlock()
        opts[option_section, "verbose"] = self.modules_verbose
        self.cons_cfg = self.consistency_mod.setup(opts)

    def _setup_camb(self, camb_options=None):
        """Load and configure CAMB, applying any supplied option overrides.

        Args:
            camb_options: Optional CAMB configuration values overriding the
                pipeline defaults.
        """
        self.camb_mod = self._load_module(
            "boltzmann/camb/camb_interface.py", "camb_interface"
        )
        defaults = dict(
            mode="all",
            lmax=2500,
            feedback=0,
            zmin=0.0,
            zmax=10.0,
            nz=100,
            kmin=1e-4,
            kmax=10.0,
            nk=1000,
            verbose=False,
        )
        defaults.update(camb_options or {})

        opts = DataBlock()
        for k, v in defaults.items():
            opts[option_section, k] = v
        self.camb_cfg = self.camb_mod.setup(opts)

    def _setup_likelihood(self, likelihood_source, likelihood_options=None):
        """Configure the Firecrown likelihood.

        Args:
            likelihood_options: Optional likelihood configuration values
                overriding the defaults.
            likelihood_source: Path or source identifier for Firecrown likelihood configuration.
            likelihood_options: Optional dictionary of likelihood configuration values to override defaults.
        """
        defaults = dict(
            likelihood_source=likelihood_source,
            sampling_parameters_sections=self.FNC,
            # read by build_likelihood via build_parameters.get_bool
            use_cluster_counts=True,
            use_mean_log_mass=False,
            use_mean_deltasigma=True,
            use_mean_reduced_shear=False,
        )
        defaults.update(likelihood_options or {})
        opts = DataBlock()
        for k, v in defaults.items():
            opts[option_section, k] = v
        self.firecrown_likelihood = FirecrownLikelihood(opts)

    # --------------------------------------------------------------- one eval
    def make_block(self, cosmo=None, fc=None):
        """Create a fresh DataBlock populated with default and override values.

        Args:
            cosmo: Optional cosmological parameter overrides.
            fc: Optional Firecrown parameter overrides.

        Returns:
            A new DataBlock ready for execution by the pipeline.
        """
        block = DataBlock()
        for k, v in {**self.DEFAULT_COSMO, **(cosmo or {})}.items():
            block[self.CP, k] = v
        for k, v in {**self.DEFAULT_FC, **(fc or {})}.items():
            block[self.FNC, k] = v
        return block

    def block_from_params(self, params):
        """Convert a sampled parameter vector into a ready-to-run DataBlock.

        Args:
            params: Values ordered according to ``PARAM_NAMES``.

        Returns:
            A new DataBlock containing the sampled values and defaults.

        Raises:
            ValueError: If the vector length does not match ``PARAM_NAMES``.
        """
        if len(params) != len(self.PARAM_NAMES):
            raise ValueError(
                f"expected {len(self.PARAM_NAMES)} parameters, " f"got {len(params)}"
            )
        cosmo, fc = {}, {}
        for (section, name), value in zip(self.PARAM_NAMES, params):
            (cosmo if section == self.CP else fc)[name] = float(value)
        return self.make_block(cosmo=cosmo, fc=fc)

    def check_bounds(self, params):
        """Check each parameter value against its corresponding strict bounds.

        Args:
            params: Values ordered according to ``PARAM_NAMES``.

        Raises:
            ValueError: If a checked value is outside or exactly on its bounds.
        """
        for (section, name), p, (lo, hi) in zip(self.PARAM_NAMES, params, self.bounds):
            if not (lo < p < hi):
                raise ValueError(f"{name}={p} outside ({lo}, {hi})")

    def run(self, block):
        """Execute all pipeline stages on a fresh DataBlock.

        Args:
            block: DataBlock to process. It must not have been used previously.

        Returns:
            The Firecrown log-likelihood stored in the DataBlock.

        Raises:
            RuntimeError: If any pipeline stage reports failure.
        """
        stages = [
            ("Consistency", lambda: self.consistency_mod.execute(block, self.cons_cfg)),
            ("CAMB", lambda: self.camb_mod.execute(block, self.camb_cfg)),
            ("Likelihood", lambda: self.firecrown_likelihood.execute(block)),
        ]
        for name, stage in stages:
            if stage() != 0:
                raise RuntimeError(f"Stage {name} failed")
        return block["likelihoods", "firecrown_like"]

    # ------------------------------------------------------------- public API
    def loglike(self, params):
        """Evaluate the log-likelihood for a sampled parameter vector.

        Args:
            params: Values ordered according to ``PARAM_NAMES``.

        Returns:
            The log-likelihood, or negative infinity if evaluation raises
            ``ValueError``.
        """
        try:
            value = self.run(self.block_from_params(params))
            self.loglike_call_count += 1
        except ValueError:
            self.loglike_error_count += 1
            self.loglike_values.append(-np.inf)
            return -np.inf
        self.loglike_values.append(value)
        return value

    def print_loglike_counter(self):
        """Display the counter of loglike evaluations and errors.

        This method prints:
        - Number of successful loglike evaluations
        - Number of times loglike returned -inf due to ValueError
        - Total number of calls

        Returns:
            tuple: (successful_calls, error_calls, total_calls)
        """
        total_calls = self.loglike_call_count + self.loglike_error_count
        print("\n" + "=" * 60)
        print("Pipeline Execution Summary:")
        print(f"  Total successful loglike calls:        {self.loglike_call_count}")
        print(f"  Loglike calls with ValueError (-inf):  {self.loglike_error_count}")
        print(f"  Total loglike calls:                   {total_calls}")
        print("=" * 60 + "\n")
        return (self.loglike_call_count, self.loglike_error_count, total_calls)

    def test(self, delta=0.0):
        """Evaluate the likelihood near the reference parameter values.

        Args:
            delta: Value added to each reference parameter before evaluation.

        Returns:
            The log-likelihood returned by :meth:`loglike`.
        """
        params = (
            np.array(
                [
                    (
                        self.DEFAULT_COSMO[name]
                        if section == self.CP
                        else self.DEFAULT_FC[name]
                    )
                    for section, name in self.PARAM_NAMES
                ]
            )
            + delta
        )
        return self.loglike(params)

    def __getstate__(self):
        """Prepare object for pickling by excluding non-serializable SWIG objects.

        GPry's checkpoint mechanism uses pickle to serialize the likelihood callable
        and its state. SWIG-wrapped C/Fortran libraries (CAMB, Consistency, Firecrown)
        contain C pointers that cannot be pickled. This method excludes them.

        Returns:
            Dictionary of picklable attributes.
        """
        state = self.__dict__.copy()
        # Remove SWIG-wrapped module objects that cannot be pickled
        state.pop("consistency_mod", None)
        state.pop("camb_mod", None)
        state.pop("likelihood_mod", None)
        # Remove their configurations (they depend on the modules)
        state.pop("cons_cfg", None)
        state.pop("camb_cfg", None)
        state.pop("likelihood_cfg", None)
        # Remove Firecrown/CosmoSIS DataBlock objects (contain SWIG pointers)
        state.pop("firecrown_likelihood", None)
        return state

    def __setstate__(self, state):
        """Restore object after unpickling and reinitialize SWIG modules.

        After unpickling, the SWIG module references and configurations must be
        recreated because they were excluded during pickling. This method
        reconstructs them from the stored configuration paths.

        Args:
            state: Dictionary of attributes from __getstate__.
        """
        self.__dict__.update(state)
        # Reinitialize the SWIG modules from stored paths and configurations
        self._setup_consistency()
        self._setup_camb(None)
        self._setup_likelihood(self.likelihood_source, None)
