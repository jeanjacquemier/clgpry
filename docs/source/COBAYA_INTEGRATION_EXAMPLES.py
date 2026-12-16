"""
Integration Guide: How to use Cobaya with the GPry Runner

This document provides practical guidance for updating your code to use
the new cobaya integration.
"""

# APPROACH 1: Minimal Change - Use exec_runner_with_cobaya() as a drop-in replacement
# ==================================================================================

# Before (original):
# from clgpry.runner import exec_runner
# runner, pipe, status, wall_time = exec_runner(...)

# After (with cobaya):
from clgpry.runner import exec_runner_with_cobaya

runner, pipe, cobaya_wrapper, status, wall_time = exec_runner_with_cobaya(
    std_path="/path/to/std_library",
    priors_path="/path/to/priors.ini",
    sampler_path="/path/to/sampler.ini",
    likelihood_source="/path/to/likelihood.yaml",
    data_sacc_path="/path/to/data.sacc",
    is_main=True,
    checkpoint="./checkpoints",
    test_only=False,
    random_seed=42,
    modules_verbose=False,
)

# The function returns an extra value: cobaya_wrapper
# You can use it for advanced parameter handling if needed
# print(cobaya_wrapper.get_param_names())


# APPROACH 2: Advanced - Full Control with CobayaModelWrapper
# ===========================================================

from clgpry.pipeline import ClusterLikelihoodPipeline
from clgpry.cobaya_model import CobayaModelWrapper
from gpry import Runner
from typing import List

# Create pipeline as usual
pipe = ClusterLikelihoodPipeline(
    std_path="/path/to/std_library",
    priors_path="/path/to/priors.ini",
    likelihood_source="/path/to/likelihood.yaml",
    data_sacc_path="/path/to/data.sacc",
    verbose=True,
)

# Cobaya names must match the order of the pipeline's sampled parameter vector.
param_names: List[str] = [name for _, name in pipe.PARAM_NAMES]
labels: List[str] = [pipe.LATEX_LABELS.get(name, name) for name in param_names]

# Create cobaya wrapper
cobaya_wrapper = CobayaModelWrapper(
    pipeline=pipe,
    param_names=param_names,
    bounds=pipe.bounds,
    ref_bounds=pipe.ref_bounds,
    labels=labels,
)

# Now you can use cobaya's features
cobaya_model = cobaya_wrapper.get_cobaya_model()
print(f"Parameters: {cobaya_wrapper.get_param_names()}")
print(f"Bounds: {cobaya_wrapper.get_bounds()}")

# Give GPry the Cobaya model directly so it uses Cobaya's priors and likelihood.
from clgpry.runner import _load_sampler_option_form_ini

options = _load_sampler_option_form_ini("/path/to/sampler.ini")

runner = Runner(
    cobaya_model,
    seed=42,
    options=options,
    checkpoint="./checkpoints",
    load_checkpoint="resume",
)

# Run as usual
runner.run()


# APPROACH 3: Hybrid - Using cobaya for diagnostics
# ==================================================

from clgpry.cobaya_model import CobayaModelWrapper

# After creating the wrapper (from either approach above)
# Use cobaya utilities for analysis
cobaya_model = cobaya_wrapper.get_cobaya_model()

# Access parameters through cobaya
params_dict = cobaya_wrapper._pipeline_params_to_cobaya([0.05, 0.3, 0.8])
print("Parameters in cobaya format:", params_dict)

# Evaluate likelihood at different points
test_params = [0.05, 0.3, 0.8]
logprior = cobaya_wrapper.logprior(test_params)
loglike = cobaya_wrapper.loglike(test_params)
logpost = cobaya_wrapper.logpost(test_params)

print(f"Log-prior: {logprior}")
print(f"Log-likelihood: {loglike}")
print(f"Log-posterior: {logpost}")


# APPROACH 4: Conditional - Use cobaya if available, fall back to original
# =========================================================================

from clgpry.cobaya_model import HAS_COBAYA

if HAS_COBAYA:
    print("Using cobaya integration...")
    runner, pipe, cobaya_wrapper, status, wall_time = exec_runner_with_cobaya(...)
    cobaya_model = cobaya_wrapper.get_cobaya_model()
else:
    print("Cobaya not available, using original runner...")
    from clgpry.runner import exec_runner
    runner, pipe, status, wall_time = exec_runner(...)


# APPROACH 5: Future - Switching to cobaya sampler
# =================================================
# (This is a future enhancement path)

# from cobaya.sampler import get_sampler
# 
# # Create cobaya wrapper
# cobaya_wrapper = CobayaModelWrapper(pipe, param_names, bounds, ref_bounds)
# cobaya_model = cobaya_wrapper.get_cobaya_model()
# 
# # Use cobaya's MCMC sampler instead of GPry
# info_sampler = {
#     'mcmc': {
#         'max_tries': 1000,
#         'Rminus1_stop': 0.01,
#     }
# }
# sampler = get_sampler(info_sampler)
# sampler.run(cobaya_model)


# BEST PRACTICES
# ==============

"""
1. CHOOSE AN APPROACH:
   - Use Approach 1 (drop-in replacement) for minimal changes
   - Use Approach 2 for more control and advanced features
   - Use Approach 3 for diagnostics and analysis
   - Use Approach 4 for robust/flexible code

2. ERROR HANDLING:
   Always wrap cobaya operations in try-except for robustness:
   
   try:
       wrapper = CobayaModelWrapper(pipe, param_names, bounds, ref_bounds)
   except ImportError:
       print("Cobaya not available, using pipeline only")
   except Exception as e:
       print(f"Error creating wrapper: {e}")
       # Fall back to original method

3. PARAMETER NAMING:
   - Pipeline uses: (section, param_name) tuples
   - Cobaya uses: "section_param_name" strings
   - CobayaModelWrapper handles conversion automatically

4. MPI USAGE:
   - Each MPI rank needs its own pipeline instance
   - Each rank automatically creates its own cobaya wrapper
   - No special MPI code needed with exec_runner_with_cobaya()

5. CLEANUP:
   Always call close() when done:
   
   try:
       wrapper = CobayaModelWrapper(...)
       # Use wrapper...
   finally:
       wrapper.close()

6. CONFIGURATION:
   - Bounds come from priors.ini
   - Reference bounds come from priors.ini (_ref_bounds suffix)
   - Sampler options come from sampler.ini [grpy] section
"""


# EXAMPLE: Complete Integration in main()
# ========================================

def run_inference():
    """Example complete inference run with cobaya integration."""
    
    import sys
    from pathlib import Path
    
    # Configuration
    std_path = Path("/path/to/cosmosis/std_library")
    priors_path = Path("/path/to/priors.ini")
    sampler_path = Path("/path/to/sampler.ini")
    likelihood_source = Path("/path/to/likelihood.yaml")
    data_sacc_path = Path("/path/to/data.sacc")
    checkpoint_dir = Path("./checkpoints")
    
    # Validate inputs
    if not all(p.exists() for p in [priors_path, sampler_path]):
        print("ERROR: Configuration files not found", file=sys.stderr)
        return False
    
    try:
        # Run with cobaya integration
        runner, pipe, cobaya_wrapper, status, wall_time = exec_runner_with_cobaya(
            std_path=str(std_path),
            priors_path=str(priors_path),
            sampler_path=str(sampler_path),
            likelihood_source=str(likelihood_source),
            data_sacc_path=str(data_sacc_path),
            is_main=True,
            checkpoint=str(checkpoint_dir),
            test_only=False,
            random_seed=42,
            modules_verbose=False,
        )
        
        # Print results
        print(f"\nInference Status: {status}")
        print(f"Wall Time: {wall_time:.2f} seconds")
        
        if "error" not in status:
            print(f"Parameters analyzed: {len(cobaya_wrapper.get_param_names())}")
            cobaya_model = cobaya_wrapper.get_cobaya_model()
            if cobaya_model:
                print("Cobaya Model available for diagnostics")
        
        # Cleanup
        cobaya_wrapper.close()
        return True
        
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_inference()
    exit(0 if success else 1)
