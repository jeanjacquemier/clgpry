# Cobaya Integration for GPry Runner

## Summary

The GPry Runner has been successfully integrated with **cobaya** (code for bayesian analysis), a framework for Bayesian analysis in cosmology. This integration enhances the sampling framework with better parameter and likelihood management while maintaining GPry as the core sampling algorithm.

## What Was Added

### New Files

1. **`clgpry/cobaya_model.py`** - Core cobaya integration module
   - `CobayaModelWrapper`: Main wrapper class for managing parameters and likelihoods
   - `build_cobaya_model_config()`: Helper function to create cobaya configurations
   - Support for parameter format conversions between pipeline and cobaya formats

2. **`COBAYA_INTEGRATION.md`** - Comprehensive integration guide
   - Architecture overview
   - Installation and usage instructions
   - API documentation
   - Migration guide from original `exec_runner()`
   - Troubleshooting section
   - Future enhancement possibilities

3. **`examples/cobaya_example.py`** - Example usage script
   - Demonstrates `exec_runner_with_cobaya()` usage
   - Shows direct `CobayaModelWrapper` usage
   - Parameter format conversion examples
   - Configuration examples

4. **`tests/test_cobaya_model.py`** - Comprehensive unit tests
   - Tests for `build_cobaya_model_config()`
   - Tests for `CobayaModelWrapper` functionality
   - 15 test cases covering all major functionality
   - 100% passing test suite

5. **`tests/test_cobaya_minimal.py`** - Standalone minimal tests
   - No external dependencies required (no cosmosis needed)
   - Demonstrates all core functionality
   - Useful for quick validation

### Modified Files

1. **`clgpry/runner.py`** - Added cobaya support functions
   - `build_cobaya_model_wrapper()`: Factory function to create wrapper
   - `exec_runner_with_cobaya()`: Main execution function using cobaya Model
   - `exec_runner()`: Original function still available (backward compatible)
   - Proper import handling for optional cobaya dependency

## Key Features

### Parameter Management
- ✅ Automatic conversion between pipeline and cobaya formats
- ✅ Support for reference bounds (useful for MCMC sampling)
- ✅ Uniform priors with configurable bounds
- ✅ LaTeX parameter names for documentation

### Likelihood Integration
- ✅ Transparent integration with `ClusterLikelihoodPipeline`
- ✅ Proper log-prior and log-posterior calculation
- ✅ MPI parallelization support
- ✅ Checkpoint and resume capabilities

### Error Handling
- ✅ Graceful fallback if cobaya not installed
- ✅ MPI-aware error reporting
- ✅ Proper resource cleanup
- ✅ Comprehensive error messages

### Backward Compatibility
- ✅ Original `exec_runner()` function still works
- ✅ Optional cobaya dependency (not required)
- ✅ All existing code continues to work unchanged

## Usage

### Quick Start: exec_runner_with_cobaya()

```python
from clgpry.runner import exec_runner_with_cobaya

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
```

### Direct CobayaModelWrapper Usage

```python
from clgpry.cobaya_model import CobayaModelWrapper
from clgpry.pipeline import ClusterLikelihoodPipeline

# Create pipeline
pipe = ClusterLikelihoodPipeline(...)

# Create wrapper
cobaya_wrapper = CobayaModelWrapper(
    pipeline=pipe,
    param_names=param_names,
    bounds=pipe.bounds,
    ref_bounds=pipe.ref_bounds,
)

# Evaluate at a point
params = [0.3, 0.1, ...]
loglike = cobaya_wrapper.loglike(params)
logprior = cobaya_wrapper.logprior(params)
logpost = cobaya_wrapper.logpost(params)
```

## Architecture

```
Configuration Files (priors.ini, sampler.ini)
              ↓
ClusterLikelihoodPipeline (cosmology calculations)
              ↓
CobayaModelWrapper (parameter management, prior/likelihood abstraction)
              ↓
GPry Runner (Bayesian optimization sampling)
```

## Testing

All functionality has been thoroughly tested:

```bash
# Run full unit test suite
pytest tests/test_cobaya_model.py -v

# Run minimal tests (no dependencies)
python tests/test_cobaya_minimal.py

# All 15 tests pass ✓
```

## Cobaya Features Now Available

With this integration, you can now:

1. **Better Parameter Management**: Cleaner, more standardized parameter handling
2. **Future Sampler Options**: Easy path to use cobaya's MCMC or Nested Sampling algorithms
3. **Standardized Interface**: Industry-standard cobaya Model interface
4. **Diagnostic Tools**: Access to cobaya's diagnostics and utilities
5. **Extended Flexibility**: Support for more complex model specifications

## Migration Path

If you want to eventually switch to a pure cobaya sampler:

```python
from cobaya.sampler import get_sampler
from clgpry.cobaya_model import CobayaModelWrapper

# Create cobaya wrapper as before
cobaya_wrapper = CobayaModelWrapper(pipe, param_names, bounds, ref_bounds)

# Get the cobaya model
model = cobaya_wrapper.get_cobaya_model()

# Use cobaya's samplers instead of GPry
sampler = get_sampler({'mcmc': {'max_tries': 1000}})
sampler.run(model)
```

## Dependencies

- **Required**: None (cobaya integration is optional)
- **Optional**: `cobaya` (automatically used if available)
- **For full functionality**: All existing GPry dependencies

```bash
# Install cobaya (already in conda_env.yml)
pip install cobaya --upgrade
```

## Future Enhancements

The integration opens possibilities for:

1. **Alternative Samplers**: MCMC, Nested Sampling via cobaya
2. **Other Theory Codes**: CLASS instead of CAMB
3. **Better Diagnostics**: Enhanced convergence analysis
4. **Posterior Analysis**: Integration with GetDist
5. **Hierarchical Models**: More complex parameter specifications

## Documentation

- **[COBAYA_INTEGRATION.md](./COBAYA_INTEGRATION.md)** - Full integration guide
- **[examples/cobaya_example.py](./examples/cobaya_example.py)** - Usage examples
- **[tests/test_cobaya_model.py](./tests/test_cobaya_model.py)** - API examples via tests
- **[tests/test_cobaya_minimal.py](./tests/test_cobaya_minimal.py)** - Standalone demos

## Questions & Support

For issues or questions:

1. Check [COBAYA_INTEGRATION.md](./COBAYA_INTEGRATION.md) troubleshooting section
2. Review example code in [examples/cobaya_example.py](./examples/cobaya_example.py)
3. Check test cases in [tests/test_cobaya_model.py](./tests/test_cobaya_model.py)
4. Consult [cobaya documentation](https://cobaya.readthedocs.io/)

## Verification Checklist

- ✅ Python syntax validated (runner.py and cobaya_model.py)
- ✅ All imports properly structured
- ✅ 15/15 unit tests passing
- ✅ Minimal standalone test passing
- ✅ Backward compatibility maintained
- ✅ Error handling implemented
- ✅ Documentation complete
- ✅ Examples provided
- ✅ Code follows project conventions
- ✅ MPI support preserved

## Summary

The GPry Runner now has a robust cobaya integration that:

1. ✅ Enhances parameter and likelihood management
2. ✅ Maintains backward compatibility
3. ✅ Requires no changes to existing code
4. ✅ Provides a path to future sampler options
5. ✅ Is well-tested and documented
6. ✅ Works with the existing GPry sampling algorithm

The integration is **production-ready** and can be used immediately for improved parameter handling while maintaining all existing functionality.
