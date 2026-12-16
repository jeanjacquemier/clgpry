# Cobaya Integration - Quick Start Guide

## Overview

The GPry Runner now integrates with **cobaya** for enhanced parameter and likelihood management.

**TL;DR**: Use `exec_runner(..., use_cobaya=True)` to enable cobaya.
The existing `exec_runner_with_cobaya()` entry point remains available.

## Installation

Cobaya is already included in `conda_env.yml`. To ensure it's installed:

```bash
pip install cobaya --upgrade
```

## Basic Usage

### Option 1: Enable Cobaya in the runner (Recommended)

```python
from clgpry.runner import exec_runner

runner, pipe, cobaya_wrapper, status, wall_time = exec_runner(
    std_path="/path/to/cosmosis/std_library",
    priors_path="/path/to/priors.ini",
    sampler_path="/path/to/sampler.ini",
    likelihood_source="/path/to/likelihood.yaml",
    data_sacc_path="/path/to/data.sacc",
    is_main=True,
    checkpoint="./checkpoints",
    test_only=False,
    use_cobaya=True,
)

print(f"Status: {status}")
print(f"Wall time: {wall_time:.2f}s")
# Keep the wrapper open until GPry post-processing is complete.
cobaya_wrapper.close()
```

That's it! You now have:
- ✅ A Cobaya Model passed directly to GPry's Runner
- ✅ Parameter names and priors read from that model by GPry
- ✅ The external likelihood routed to ClusterLikelihoodPipeline
- ✅ All GPry features preserved
- ✅ Optional cobaya utilities

### Option 2: Advanced Usage

```python
from clgpry.cobaya_model import CobayaModelWrapper

# Create wrapper with mock or real pipeline
wrapper = CobayaModelWrapper(
    pipeline=pipe,
    param_names=param_names,
    bounds=bounds,
    ref_bounds=ref_bounds,
)

# Evaluate at a point
params = [0.05, 0.3, 0.8]
print(wrapper.logprior(params))      # Log-prior
print(wrapper.loglike(params))       # Log-likelihood  
print(wrapper.logpost(params))       # Log-posterior
```

## Key Classes & Functions

### CobayaModelWrapper
Main wrapper for cobaya integration.

**Methods:**
- `loglike(params)` - Evaluate likelihood
- `logprior(params)` - Evaluate uniform prior
- `logpost(params)` - Evaluate posterior
- `get_param_names()` - Get parameter names
- `get_bounds()` - Get parameter bounds
- `get_cobaya_model()` - Get the Cobaya Model passed to GPry's Runner
- `close()` - Cleanup resources

The Cobaya model is supplied as GPry's first `Runner` argument. Do not pass
separate `bounds`, `ref_bounds`, or `params` arguments in Cobaya mode.

### exec_runner(..., use_cobaya=True)
Run GPry with cobaya integration. `exec_runner_with_cobaya()` delegates to this
mode and retains its existing interface.

**Returns:** `(runner, pipe, cobaya_wrapper, status, wall_time)`

### build_cobaya_model_wrapper()
Factory function for creating CobayaModelWrapper instances.

## Common Tasks

### Evaluate Likelihood at Multiple Points
```python
points = [
    [0.05, 0.3, 0.8],
    [0.06, 0.32, 0.75],
    [0.04, 0.28, 0.85],
]

for params in points:
    logpost = wrapper.logpost(params)
    print(f"Parameters: {params}, Log-posterior: {logpost}")
```

### Check if Parameter is Within Bounds
```python
test_params = [0.05, 0.3, 0.8]
logprior = wrapper.logprior(test_params)
if logprior == 0.0:
    print("Within bounds")
else:
    print("Outside bounds")
```

### Safe Usage with Error Handling
```python
from clgpry.cobaya_model import HAS_COBAYA

try:
    if HAS_COBAYA:
        runner, pipe, cobaya_wrapper, status, wt = exec_runner_with_cobaya(...)
    else:
        # Fallback to original
        from clgpry.runner import exec_runner
        runner, pipe, status, wt = exec_runner(...)
except Exception as e:
    print(f"Error: {e}")
finally:
    if 'cobaya_wrapper' in locals():
        cobaya_wrapper.close()
```

## Configuration

### Priors (priors.ini)
```ini
[cosmological_parameters]
omega_b = 0.04 0.05 0.06        # min central max
omega_m = 0.20 0.30 0.50
omega_b_ref_bounds = 0.047 0.051  # min max (optional)

[firecrown_number_counts]
S8 = 0.70 0.80 0.95
```

### Sampler Options (sampler.ini)
```ini
[grpy]
n_initial = 30
max_initial = 1000
max_total = 400
```

## Testing

Run tests to verify installation:

```bash
# Full unit tests
pytest tests/test_cobaya_model.py -v

# Minimal model tests (requires Cobaya; does not require CosmoSIS)
python tests/test_cobaya_minimal.py
```

Run the unit tests with `pytest tests/test_cobaya_model.py -v`.

## Troubleshooting

### ImportError: cobaya is not installed
```bash
pip install cobaya --upgrade
```

### ImportError: cosmosis not found
This is expected in development environments. Use the original `exec_runner()` or install CosmoSIS.

### Parameter mismatch errors
Verify:
1. Number of bounds = number of parameters
2. Parameter names match between sections
3. Sections in priors.ini are correct

## Documentation

- **[COBAYA_INTEGRATION.md](./COBAYA_INTEGRATION.md)** - Full guide
- **[COBAYA_INTEGRATION_EXAMPLES.py](./COBAYA_INTEGRATION_EXAMPLES.py)** - 5 usage patterns
- **[examples/cobaya_example.py](./examples/cobaya_example.py)** - Code examples
- **[tests/test_cobaya_model.py](./tests/test_cobaya_model.py)** - API examples

## FAQ

**Q: Do I need to change my existing code?**
A: No. The original `exec_runner()` still works. Use `exec_runner_with_cobaya()` to get cobaya features.

**Q: Is cobaya required?**
A: Only for `--use-cobaya` / `exec_runner_with_cobaya()`. The default `exec_runner()` remains available without it.

**Q: What's the performance overhead?**
A: Minimal. Parameter conversion is O(n) where n is number of parameters.

**Q: Can I use other cobaya samplers?**
A: Yes! See COBAYA_INTEGRATION_EXAMPLES.py for future sampler examples.

**Q: What about MPI?**
A: Fully supported. Each rank creates its own pipeline and wrapper.

## Examples

See these files for complete examples:
- `examples/cobaya_example.py` - Basic examples
- `COBAYA_INTEGRATION_EXAMPLES.py` - 5 integration patterns
- `tests/test_cobaya_minimal.py` - Standalone demo

## Support

For questions or issues:
1. Check [COBAYA_INTEGRATION.md](./COBAYA_INTEGRATION.md) troubleshooting
2. Review examples in `examples/cobaya_example.py`
3. Run tests: `python tests/test_cobaya_minimal.py`

## Status

✅ **Production Ready** - All tests passing, documentation complete, fully functional.
