[![Build and Check](https://github.com/jeanjacquemier/clgpry/actions/workflows/ci.yml/badge.svg)](https://github.com/jeanjacquemier/clgpry/actions/workflows/ci.yml)
[![Coverage Status](https://codecov.io/gh/jeanjacquemier/clgpry/branch/main/graph/badge.svg)](https://codecov.io/gh/jeanjacquemier/clgpry)


<p align="center">
<img src="./docs/source/clgpry_logo.png" alt="drawing"" style="display: block; margin: auto; "/>
</p>


# clgpry

`clgpry` is a research-stage Python package for evaluating galaxy-cluster
cosmology likelihoods. It connects CosmoSIS consistency and CAMB modules to a
Firecrown likelihood, with parameter bounds and defaults loaded from an INI
file. The pipeline is designed to provide a likelihood function for Bayesian
sampling workflows such as those built with GPRy.

> **Status:** Alpha. A working installation also needs compatible external
> CosmoSIS, Firecrown, CROW, and cluster-data resources. These are not all
> included in this repository.

## Requirements

- Python 3.8 or later
- The Python dependencies listed in `pyproject.toml` (including NumPy,
  Matplotlib, CosmoSIS, Firecrown, and GPRy)
- A CosmoSIS standard library containing the Consistency and CAMB modules
- Compatible Firecrown/CROW dependencies, including the cluster modeling
  libraries used by the likelihood
- A Firecrown likelihood source and the required cluster SACC data file

The precise installation steps for the scientific dependencies depend on your
platform and the versions of CosmoSIS, Firecrown, and CROW you use. Set up that
environment first, then install this package:

```bash
git clone https://github.com/jeanjacquemier/clgpry.git
cd clgpry
conda env update -f conda_env.yml 
conda activate clgpry_env
pip install .
conda env config vars set CSL_DIR=${CONDA_PREFIX}/cosmosis-standard-library
conda deactivate
conda activate clgpry_env

cd ${CONDA_PREFIX}
source ${CONDA_PREFIX}/bin/cosmosis-configure
cosmosis-build-standard-library main

cd ..
git clone https://github.com/PolyChord/PolyChordLite.git
cd PolyChordLite
pip install . 
```

## Configuration and data

Tips: a data folder containing all the needed files can be copied from the tests directory

The default cosmological and Firecrown parameters and their sampling bounds
are read from [`data/priors_file.ini`](./tests/data/priors_file.ini). In each section,
a single numeric value fixes a parameter; three values (`minimum central
maximum`) mark it as sampled and define its bounds. Note: The central is not taking into account. We leave it to be compliant with cosmosis if the user want to compare cosmosis MCMC vs GPRy Gaussain Process Regressar. The pipeline preserves
the order of sampled parameters as they appear in the INI sections.

[`data/sampler_file.ini`](./tests/data/sampler_file.ini) is an example CosmoSIS sampler
configuration. Review its paths and options for your environment before using
it: it contains machine-specific paths.
Note: Only the [grpy] section is used by the clgpry package. The other values ​​are retained to ensure compatibility with cosmosis.


The repository does not include the cluster SACC dataset or a likelihood
source. In particular, `clgpry.likelihood.build_likelihood` currently loads
`./tests/data/clusters_sacc_file_cov.sacc` relative to the process working directory.
Provide that file in the expected location (or adapt the likelihood source for
your data) before building or running that likelihood.

## Using the pipeline
### From the command line
```bash
clgpry-run -h
```

## Development

Install the development extras and run the test suite with:

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/units
```

The functional integration check requires the scientific dependencies and a
built CosmoSIS standard library. Set `CSL_DIR` to that library and run:

```bash
bash tests/functionals/functional.sh
```

By default, the functional script runs the sampler and verifies its corner
plot. Set `CLGPRY_FUNCTIONAL_TEST_ONLY=true` to run a shorter likelihood
integration check instead, verifying the reported status for both Cobaya and
default modes in separate output directories. GitHub Actions uses this
smoke-test mode after the unit tests pass. Its environment installs
[PolyChord](https://github.com/PolyChord/PolyChordLite) in serial mode and checks
that GPry selects and runs it; PolyChord has its own license.

## License

The project metadata declares the BSD-3-Clause License.
