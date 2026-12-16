# Cobaya Integration Guide

## Overview

This project now includes integration with **cobaya** (code for bayesian analysis), a framework for Bayesian analysis in cosmology. The integration uses cobaya's powerful `Model` class for parameter and likelihood management while maintaining **GPry** as the primary sampling algorithm.

## Architecture

GPry receives a Cobaya `Model` directly as the first argument to `Runner`.
The model defines the sampled parameters and priors, and its external likelihood
calls `ClusterLikelihoodPipeline.loglike` in the pipeline's parameter order.

```
Cobaya Model (parameter names, priors, external likelihood)
        ↓
GPry Runner(model, ...)
        ↓
ClusterLikelihoodPipeline.loglike (evaluate likelihood)
```

## Installation

Cobaya is already included in the conda environment (`conda_env.yml`). To install manually:

```bash
pip install cobaya --upgrade
```

## Usage

### Basic Usage: exec_runner_with_cobaya()

The new function `exec_runner_with_cobaya()` is the main entry point for using cobaya with GPry:

```python
from clgpry.runner import exec_runner_with_cobaya

# Execute runner with cobaya Model integration
runner, pipe, cobaya_wrapper, status, wall_time = exec_runner_with_cobaya(
    std_path="/path/to/cosmosis/std_library",
    priors_path="/path/to/priors.ini",
    sampler_path="/path/to/sampler.ini",
    likelihood_source="/path/to/likelihood.yaml",
    data_sacc_path="/path/to/data.sacc",
    is_main=True,
    checkpoint="./checkpoints",
    test_only=False,
    random_seed=42,
    modules_verbose=True,
)

print(f"Status: {status}")
print(f"Wall time: {wall_time:.2f} seconds")

# Close after any Runner post-processing is complete.
cobaya_wrapper.close()
```

### Direct Usage: CobayaModelWrapper

For more control, use `CobayaModelWrapper` directly:

```python
from clgpry.cobaya_model import CobayaModelWrapper
from clgpry.pipeline import ClusterLikelihoodPipeline

# Create pipeline
pipe = ClusterLikelihoodPipeline(
    std_path=std_path,
    priors_path=priors_path,
    likelihood_source=likelihood_source,
    data_sacc_path=data_sacc_path,
)

# Cobaya sampled names must match the pipeline's parameter vector order.
param_names = [name for _, name in pipe.PARAM_NAMES]
labels = [pipe.LATEX_LABELS.get(name, name) for name in param_names]

# Build the model used by GPry.
cobaya_wrapper = CobayaModelWrapper(
    pipeline=pipe,
    param_names=param_names,
    bounds=pipe.bounds,
    ref_bounds=pipe.ref_bounds,
    labels=labels,
)

cobaya_model = cobaya_wrapper.get_cobaya_model()

# Pass the Cobaya Model as Runner's first argument; do not pass separate
# bounds/ref_bounds/params because they are contained in the model.
from gpry import Runner
runner = Runner(cobaya_model, options=options, checkpoint=checkpoint)
runner.run()

# Keep the model open while using the Runner, then release it.
cobaya_wrapper.close()
```

### Configuration Options

#### Priors and Bounds

The priors are defined in the priors INI file. Each parameter has:
- **min/max bounds**: Define the sampling range
- **central value**: Starting point for optimization
- **ref_bounds** (optional): Reference bounds for MCMC tuning

Example `priors.ini`:
```ini
[cosmological_parameters]
omega_b = 0.00 0.05 0.10          # min central max
omega_m = 0.20 0.30 0.50
h0 = 0.60 0.68 0.80

omega_b_ref_bounds = 0.04 0.06    # min max for reference

[firecrown_number_counts]
S8 = 0.70 0.80 0.95
```

#### Sampler Options

GPry sampler options are loaded from the `[grpy]` section in the sampler INI file:

```ini
[grpy]
n_initial = 30              # Initial samples before active learning
max_initial = 1000          # Maximum initial samples
max_total = 400             # Maximum total samples
```

## Module Structure

### clgpry/cobaya_model.py

Contains the main cobaya integration classes:

- **`build_cobaya_model_config()`**: Creates cobaya Model configuration dict
- **`CobayaModelWrapper`**: Main wrapper class providing:
  - Parameter management
  - Likelihood evaluation through the pipeline
  - Log-prior and log-posterior calculations
  - Integration with cobaya's Model class

### clgpry/runner.py (Modified)

New functions and imports:

- **`build_cobaya_model_wrapper()`**: Factory function to create wrapper
- **`exec_runner_with_cobaya()`**: Main execution function using cobaya Model
- **`exec_runner()`**: Original function still available for backward compatibility

## Features

### Parameter Management
- Automatic conversion between pipeline and cobaya parameter representations
- Support for reference bounds for MCMC-style sampling
- LaTeX parameter names for documentation

### Likelihood Integration
- Transparent integration with ClusterLikelihoodPipeline
- Proper handling of MPI parallelization
- Checkpoint and resume capabilities

### Error Handling
- Graceful fallback if cobaya is not installed
- MPI-aware error reporting
- Proper resource cleanup

## Migration Guide

### From Original exec_runner() to exec_runner_with_cobaya()

**Before:**
```python
runner, pipe, status, wall_time = exec_runner(
    std_path=std_path,
    priors_path=priors_path,
    sampler_path=sampler_path,
    likelihood_source=likelihood_source,
    data_sacc_path=data_sacc_path,
    is_main=is_main,
    checkpoint=checkpoint,
    test_only=test_only,
    random_seed=random_seed,
    modules_verbose=modules_verbose,
)
```

**After:**
```python
runner, pipe, cobaya_wrapper, status, wall_time = exec_runner_with_cobaya(
    std_path=std_path,
    priors_path=priors_path,
    sampler_path=sampler_path,
    likelihood_source=likelihood_source,
    data_sacc_path=data_sacc_path,
    is_main=is_main,
    checkpoint=checkpoint,
    test_only=test_only,
    random_seed=random_seed,
    modules_verbose=modules_verbose,
)
```

The main difference is the additional return value: `cobaya_wrapper`.

## Benefits of Cobaya Integration

1. **Better Parameter Abstraction**: Cleaner parameter representation and management
2. **Future Sampler Options**: Easy to switch to other samplers (MCMC, Nested Sampling, etc.)
3. **Standardized Interface**: Uses industry-standard cobaya Model interface
4. **Enhanced Functionality**: Access to cobaya utilities and diagnostics
5. **Backward Compatibility**: Original `exec_runner()` still available

## Advanced Usage

### Custom Likelihood Evaluation

```python
from clgpry.cobaya_model import CobayaModelWrapper

# Create wrapper
cobaya_wrapper = CobayaModelWrapper(pipe, param_names, bounds, ref_bounds)

# Evaluate at multiple points
param_sets = [
    [0.3, 0.1, ...],
    [0.35, 0.12, ...],
    [0.32, 0.11, ...],
]

for params in param_sets:
    logpost = cobaya_wrapper.logpost(params)
    print(f"Parameters: {params}, Log-posterior: {logpost}")
```

### Accessing Cobaya Model Directly

```python
cobaya_model = cobaya_wrapper.get_cobaya_model()

# Use cobaya's model interface
result = cobaya_model.logposterior([0.3, 0.1, ...])
```

## Troubleshooting

### ImportError: cobaya is not installed

Install cobaya:
```bash
pip install cobaya --upgrade
```

Or use the original `exec_runner()` which doesn't require cobaya.

### Parameter Mismatch Errors

Ensure that:
1. Parameter names in `priors.ini` match those expected by the pipeline
2. Number of bounds matches number of parameters
3. Parameter sections are correctly specified

### MPI Issues

The integration is MPI-aware. Ensure:
1. All ranks create their own pipeline instances
2. Cobaya wrapper is initialized on each rank
3. Checkpoint directory is accessible from all ranks

## Future Enhancements

The cobaya integration opens possibilities for:
1. Switching to cobaya's MCMC or Nested Sampling algorithms
2. Using other theory codes (CLASS instead of CAMB)
3. Better diagnostic plots and convergence analysis
4. Integration with GetDist for posterior analysis
5. Hierarchical model specifications

## References

- [Cobaya Documentation](https://cobaya.readthedocs.io/)
- [Cobaya GitHub](https://github.com/CobayaSampler/cobaya)
- [GPry Documentation](https://gpry.readthedocs.io/)
- [CosmoSIS Documentation](https://cosmosis.readthedocs.io/)

## Support

For issues or questions about the cobaya integration:
1. Check the troubleshooting section above
2. Review cobaya's documentation
3. Examine error messages in the checkpoint logs
4. File an issue in the repository with detailed error output
