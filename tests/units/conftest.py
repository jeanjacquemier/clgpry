"""Lightweight stand-ins for optional scientific dependencies."""

import sys
import types
from enum import IntFlag


def _module(name, package=False):
    module = types.ModuleType(name)
    if package:
        module.__path__ = []
    sys.modules[name] = module
    return module


class DataBlock(dict):
    pass


class _FirecrownLikelihood:
    def __init__(self, options):
        self.options = options

    def execute(self, block):
        block["likelihoods", "firecrown_like"] = -1.0
        return 0


class _ClusterProperty(IntFlag):
    NONE = 0
    COUNTS = 1
    MASS = 2
    DELTASIGMA = 4
    SHEAR = 8


class _Placeholder:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


cosmosis = _module("cosmosis", package=True)
datablock = _module("cosmosis.datablock")
datablock.DataBlock = DataBlock
datablock.option_section = "options"
cosmosis.datablock = datablock

firecrown = _module("firecrown", package=True)
connector = _module("firecrown.connector", package=True)
connector_cosmosis = _module("firecrown.connector.cosmosis", package=True)
connector_likelihood = _module("firecrown.connector.cosmosis.likelihood")
connector_likelihood.FirecrownLikelihood = _FirecrownLikelihood
connector.cosmosis = connector_cosmosis
connector_cosmosis.likelihood = connector_likelihood
firecrown.connector = connector
firecrown_likelihood = _module("firecrown.likelihood")
for name in (
    "ConstGaussian",
    "BinnedClusterShearProfile",
    "BinnedClusterNumberCounts",
    "Likelihood",
    "NamedParameters",
):
    setattr(firecrown_likelihood, name, _Placeholder)
firecrown.likelihood = firecrown_likelihood
modeling_tools = _module("firecrown.modeling_tools")
modeling_tools.ModelingTools = _Placeholder
firecrown.modeling_tools = modeling_tools

gpry = _module("gpry")


class Runner:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.run_called = False

    def run(self):
        self.run_called = True


gpry.Runner = Runner

requests = _module("requests", package=True)
requests.options = object()

pyccl = _module("pyccl", package=True)
pyccl.CosmologyVanillaLCDM = _Placeholder
pyccl.halos = types.SimpleNamespace(MassFuncDespali16=_Placeholder)

sacc = _module("sacc")
sacc.Sacc = _Placeholder

crow = _module("crow", package=True)
crow.ClusterAbundance = _Placeholder
crow.ClusterShearProfile = _Placeholder
crow.kernel = types.SimpleNamespace(SpectroscopicRedshift=_Placeholder)
crow.mass_proxy = types.SimpleNamespace(MurataUnbinned=_Placeholder)
crow.completeness_models = types.SimpleNamespace(CompletenessAguena16=_Placeholder)
properties = _module("crow.properties")
properties.ClusterProperty = _ClusterProperty
recipes = _module("crow.recipes", package=True)
binned_grid = _module("crow.recipes.binned_grid")
binned_grid.GridBinnedClusterRecipe = _Placeholder
recipes.binned_grid = binned_grid
crow.properties = properties
crow.recipes = recipes
