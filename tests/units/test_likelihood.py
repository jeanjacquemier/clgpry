import importlib.util
from pathlib import Path
import sys

_LIKELIHOOD_FILE = Path(__file__).resolve().parent / "../data" / "likelihood_file.py"

_SPEC = importlib.util.spec_from_file_location("clgpry_likelihood_file", _LIKELIHOOD_FILE)
likelihood_file = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = likelihood_file
_SPEC.loader.exec_module(likelihood_file)

build_likelihood = likelihood_file.build_likelihood
get_cluster_abundance = likelihood_file.get_cluster_abundance
get_cluster_recipe = likelihood_file.get_cluster_recipe
get_cluster_shear_profile = likelihood_file.get_cluster_shear_profile


def test_get_cluster_abundance_uses_expected_cosmology_and_mass_function(monkeypatch):
    import pyccl

    calls = {}

    def mass_function(**kwargs):
        calls["mass_function"] = kwargs
        return "mass function"

    def abundance(**kwargs):
        calls["abundance"] = kwargs
        return "abundance"

    monkeypatch.setattr(pyccl.halos, "MassFuncDespali16", mass_function)
    monkeypatch.setattr(pyccl, "CosmologyVanillaLCDM", lambda: "cosmology")
    monkeypatch.setattr(likelihood_file, "ClusterAbundance", abundance)

    assert get_cluster_abundance() == "abundance"
    assert calls["mass_function"] == {"mass_def": "200c"}
    assert calls["abundance"] == {
        "halo_mass_function": "mass function",
        "cosmo": "cosmology",
    }


def test_get_cluster_shear_profile_uses_configured_switches(monkeypatch):
    import pyccl

    calls = {}
    monkeypatch.setattr(pyccl.halos, "MassFuncDespali16", lambda **kwargs: "hmf")
    monkeypatch.setattr(pyccl, "CosmologyVanillaLCDM", lambda: "cosmo")
    monkeypatch.setattr(
        likelihood_file,
        "ClusterShearProfile",
        lambda **kwargs: calls.update(kwargs) or "shear",
    )

    assert get_cluster_shear_profile() == "shear"
    assert calls == {
        "cosmo": "cosmo",
        "halo_mass_function": "hmf",
        "cluster_concentration": None,
        "is_delta_sigma": True,
        "use_beta_s_interp": False,
        "two_halo_term": False,
        "boost_factor": False,
    }


def test_get_cluster_recipe_builds_grid_and_sets_beta_when_requested(monkeypatch):
    calls = {}

    class Theory:
        def set_beta_parameters(self, *args):
            calls["beta"] = args

    monkeypatch.setattr(
        likelihood_file.kernel, "SpectroscopicRedshift", lambda: "redshift"
    )
    monkeypatch.setattr(
        likelihood_file.completeness_models,
        "CompletenessAguena16",
        lambda: "completeness",
    )
    monkeypatch.setattr(
        likelihood_file.mass_proxy,
        "MurataUnbinned",
        lambda **kwargs: calls.update(mass_distribution=kwargs) or "mass distribution",
    )
    monkeypatch.setattr(
        likelihood_file,
        "GridBinnedClusterRecipe",
        lambda **kwargs: calls.update(recipe=kwargs) or "recipe",
    )
    theory = Theory()

    assert get_cluster_recipe(theory, is_reduced_shear=True) == "recipe"
    assert calls["beta"] == (10.0, 5.0)
    assert calls["mass_distribution"] == {
        "pivot_log_mass": 14.3,
        "pivot_redshift": 0.5,
    }
    assert calls["recipe"]["cluster_theory"] is theory
    assert calls["recipe"]["redshift_grid_size"] == 20
    assert calls["recipe"]["mass_interval"] == (12.0, 15.5)
    assert calls["recipe"]["true_z_interval"] == (0.2, 0.8)

    calls.clear()
    assert get_cluster_recipe(theory) == "recipe"
    assert "beta" not in calls


def test_build_likelihood_combines_enabled_properties_and_reads_sacc_data(monkeypatch):
    import sacc

    constructed = {}
    monkeypatch.setenv("CLG_DATA", "/functional/clusters.sacc")
    monkeypatch.setattr(likelihood_file, "get_cluster_abundance", lambda: "abundance")
    monkeypatch.setattr(likelihood_file, "get_cluster_shear_profile", lambda: "shear")
    monkeypatch.setattr(
        likelihood_file, "get_cluster_recipe", lambda theory, **kwargs: f"recipe:{theory}"
    )

    class FakeNamedParameters:
        def get_bool(self, name, default):
            return {
                "use_cluster_counts": True,
                "use_mean_log_mass": False,
                "use_mean_deltasigma": True,
                "use_mean_reduced_shear": False,
            }.get(name, default)

    class FakeLikelihood:
        def __init__(self, components):
            constructed["components"] = components

        def read(self, data):
            constructed["data"] = data

    class FakeSacc:
        @staticmethod
        def load_fits(path):
            constructed["path"] = path
            return "sacc data"

    monkeypatch.setattr(likelihood_file, "NamedParameters", FakeNamedParameters)
    monkeypatch.setattr(likelihood_file, "ConstGaussian", FakeLikelihood)
    monkeypatch.setattr(
        likelihood_file,
        "BinnedClusterNumberCounts",
        lambda *args: ("counts", args),
    )
    monkeypatch.setattr(
        likelihood_file,
        "BinnedClusterShearProfile",
        lambda *args: ("shear", args),
    )
    monkeypatch.setattr(likelihood_file, "ModelingTools", lambda: "modeling tools")
    monkeypatch.setattr(sacc, "Sacc", FakeSacc)

    likelihood, tools = build_likelihood(FakeNamedParameters())

    assert tools == "modeling tools"
    assert constructed["path"] == "/functional/clusters.sacc"
    assert constructed["data"] == "sacc data"
    assert len(constructed["components"]) == 2
    assert constructed["components"][0][0] == "counts"
    assert constructed["components"][1][0] == "shear"
    assert constructed["components"][0][1][0] == (
        likelihood_file.ClusterProperty.COUNTS
        | likelihood_file.ClusterProperty.DELTASIGMA
    )
