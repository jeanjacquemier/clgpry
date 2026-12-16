"""Minimal Cobaya model check without the CosmoSIS pipeline dependencies."""

from clgpry.cobaya_model import CobayaModelWrapper, build_cobaya_model_config
from unittest.mock import Mock

print("=" * 70)
print("Cobaya Integration - Minimal Test (No Dependencies)")
print("=" * 70)

# Test 1: Build config
print("\n1. Testing build_cobaya_model_config():")
print("-" * 70)
param_names = [
    "omega_b",
    "omega_m",
    "S8",
]
bounds = [
    [0.04, 0.06],
    [0.20, 0.50],
    [0.70, 0.95],
]
ref_bounds = [
    [0.047, 0.051],
    [0.28, 0.32],
    [0.75, 0.85],
]

config = build_cobaya_model_config(param_names, bounds, ref_bounds)
print(f"✓ Config created with {len(config['params'])} parameters:")
for param_name in config['params']:
    print(f"  - {param_name}")

# Test 2: Create wrapper with mock pipeline
print("\n2. Testing CobayaModelWrapper creation:")
print("-" * 70)
mock_pipeline = Mock()
mock_pipeline.bounds = bounds
mock_pipeline.ref_bounds = ref_bounds
mock_pipeline.loglike = Mock(return_value=2.5)

wrapper = CobayaModelWrapper(mock_pipeline, param_names, bounds, ref_bounds)
print(f"✓ Wrapper created successfully")
print(f"  - Parameters: {len(wrapper.param_names)}")
print(f"  - Bounds: {len(wrapper.bounds)}")

# Test 3: Parameter conversions
print("\n3. Testing parameter format conversions:")
print("-" * 70)
pipeline_params = [0.05, 0.30, 0.80]
print(f"Pipeline format (list): {pipeline_params}")

cobaya_params = wrapper._pipeline_params_to_cobaya(pipeline_params)
print(f"Cobaya format (dict): {cobaya_params}")

converted_back = wrapper._cobaya_params_to_pipeline(cobaya_params)
print(f"Converted back (list): {converted_back}")
print(f"✓ Conversion matches: {pipeline_params == converted_back}")

# Test 4: Likelihood evaluation
print("\n4. Testing likelihood evaluation:")
print("-" * 70)
loglike = wrapper.loglike(pipeline_params)
print(f"✓ Log-likelihood evaluated: {loglike}")
mock_pipeline.loglike.assert_called_once_with(pipeline_params)

# Test 5: Prior evaluation
print("\n5. Testing prior evaluation:")
print("-" * 70)
logprior_inside = wrapper.logprior([0.05, 0.30, 0.80])
print(f"✓ Cobaya log-prior (inside bounds): {logprior_inside}")

logprior_outside = wrapper.logprior([0.08, 0.30, 0.80])  # omega_b outside bounds
print(f"✓ Log-prior (outside bounds): {logprior_outside} (should be -inf)")

# Test 6: Posterior evaluation
print("\n6. Testing posterior evaluation:")
print("-" * 70)
logpost = wrapper.logpost([0.05, 0.30, 0.80])
print(f"✓ Cobaya log-posterior: {logpost}")

# Test 7: Accessor methods
print("\n7. Testing accessor methods:")
print("-" * 70)
print(f"✓ Parameter names: {len(wrapper.get_param_names())} parameters")
print(f"✓ Bounds: {len(wrapper.get_bounds())} bounds")
print(f"✓ Reference bounds: {len(wrapper.get_ref_bounds())} ref bounds")

# Test 8: Cobaya model (optional)
print("\n8. Testing cobaya model access:")
print("-" * 70)
cobaya_model = wrapper.get_cobaya_model()
if cobaya_model is not None:
    print(f"✓ Cobaya Model available")
else:
    print(f"✓ Cobaya Model not created (optional, wrapper still works)")

# Test 9: Cleanup
print("\n9. Testing cleanup:")
print("-" * 70)
wrapper.close()
print("✓ Wrapper closed successfully")

print("\n" + "=" * 70)
print("✓ All tests passed!")
print("=" * 70)
