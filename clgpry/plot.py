import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import numpy as np




def save_loglike_histogram(
    loglike_values_path, output_path="loglike_histogram.png", bins=50
):
    """Generate and save a histogram of loglike values from a .npy file.

    Args:
        loglike_values_path: Path to the .npy file containing loglike values.
        output_path: Path where the histogram figure will be saved.
            Default: "loglike_histogram.png"
        bins: Number of bins for the histogram (for finite values).
            Default: 50

    Returns:
        str: Path to the saved figure.
    """
    with open(loglike_values_path, "rb") as f:
        values_array = np.load(f)
        _save_loglike_histogram(values_array, output_path=output_path, bins=bins)


def _save_loglike_histogram(
    loglike_values, output_path="loglike_histogram.png", bins=50
):
    """Generate and save a histogram of loglike values.

    Creates a histogram showing the distribution of loglike return values
    collected during pipeline execution. Separates successful values from
    -inf (error) values.

    Args:
        loglike_values: numpy array of loglike values collected during pipeline execution.
        output_path: Path where the histogram figure will be saved.
            Default: "loglike_histogram.png"
        bins: Number of bins for the histogram (for finite values).
            Default: 50

    Returns:
        str: Path to the saved figure.

    Raises:
        ValueError: If no loglike values have been collected yet.
    """

    # Separate finite values from -inf values

    finite_values = loglike_values[np.isfinite(loglike_values)]
    error_count = np.sum(~np.isfinite(loglike_values))

    # Create figure with histogram
    fig, ax = plt.subplots(figsize=(10, 6))

    if len(finite_values) > 0:
        ax.hist(
            finite_values,
            bins=bins,
            alpha=0.7,
            color="steelblue",
            edgecolor="black",
            label="Finite values",
        )

    # Add text annotation for errors
    if error_count > 0:
        ax.text(
            0.02,
            0.98,
            f"Failed evaluations (-inf): {error_count}",
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    # Labels and title
    ax.set_xlabel("Log-Likelihood Value", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(
        "Distribution of Log-Likelihood Values", fontsize=14, fontweight="bold"
    )
    ax.grid(True, alpha=0.3)

    # Add statistics text
    if len(finite_values) > 0:
        stats_text = (
            f"Statistics (finite values only):\n"
            f"  Mean: {finite_values.mean():.4f}\n"
            f"  Std:  {finite_values.std():.4f}\n"
            f"  Min:  {finite_values.min():.4f}\n"
            f"  Max:  {finite_values.max():.4f}\n"
            f"  Count: {len(finite_values)}"
        )
        ax.text(
            0.98,
            0.98,
            stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            horizontalalignment="right",
            bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.5),
            family="monospace",
        )

    plt.rcParams["text.usetex"] = False
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nHistogram saved to: {output_path}")
    if len(finite_values) > 0:
        print(f"  Finite values: {len(finite_values)}")
    if error_count > 0:
        print(f"  Error values (-inf): {error_count}")

    return output_path



"""Parse and visualize GPR kernel parameters from log output."""
def parse_gpr_kernel(log_file):
    """
    Parse a GRPy log file to extract coefficient and length_scale values from GPR kernel lines.
    
    Example log:
    "Current GPR kernel: 6.86**2 * RBF(length_scale=[0.312, 0.181, 0.0383, 0.182]) "
   
    Args:
        log_file: Path object to the log file or string content
    
    Returns:
        tuples of 2 numpy arrays: constantKernel and length_scales
    """
    if isinstance(log_file, str):
        # Check if it looks like file content (contains newline or RBF)
        if '\n' in log_file or 'RBF' in log_file:
            content = log_file
        else:
            # Treat as file path
            log_file = Path(log_file)
            content = log_file.read_text(encoding="utf-8", errors="replace")
    else:
        # It's a Path object
        content = log_file.read_text(encoding="utf-8", errors="replace")
    
    constantKernel = []
    length_scales = []
    for kernel_line in content.split('\n'):
        if kernel_line.find('RBF')>-1:

            # Extract coefficient (e.g., 186**2)
            coeff_match = re.search(r"(\d+)\*\*(\d+)", kernel_line)
            if coeff_match:
                base = float(coeff_match.group(1))
                exponent = float(coeff_match.group(2))
                constantKernel.append(base**exponent)

        
            # Extract length_scale values
            scales_match = re.search(r"length_scale=\[(.*?)\]", kernel_line)
            if scales_match:
                scales_str = scales_match.group(1)
                length_scales.append([float(x.strip()) for x in scales_str.split(",")])

    return np.array(constantKernel), length_scales


def plot_gpr_kernel(gpry_log_content, output_file=None):
    """
    Parse and plot the GPR kernel values.

    Args:
        gpry_log_content (str or Path): The GPry log file path or content to parse
        output_file (str): Optional path to save the plot
    """
    constantKernel, length_scales = parse_gpr_kernel(gpry_log_content)

    if len(constantKernel) == 0:
        raise ValueError("Could not parse kernel line")
    
    if len(length_scales) == 0:
        raise ValueError("Could not parse kernel line")

    # Convert list of lists to 2D array
    length_scales_array = np.array(length_scales)
    
    nb_free_parameters = length_scales_array.shape[1] if length_scales_array.ndim > 1 else 1
    
    # Create figure with subplots
    fig, axes = plt.subplots(2 , 1, figsize=(12, 6))

    axes[0].plot(constantKernel)
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("Constant Kernel Value")

    for i in range(nb_free_parameters):
        axes[1].plot(length_scales_array[:,i], label=f"Parameter Index {i}")
        axes[1].set_xlabel("length scale")
    axes[1].set_yscale('log')
    axes[1].legend()
    
    if output_file:
        plt.savefig(output_file)
    
    plt.show()


'''CONVERGENCE PLOT'''
CRITERIA = ("CorrectCounter", "GaussianKL", "TrainAlignment")
CANON = {name.lower(): name for name in CRITERIA}

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan"

# Capture : nom, valeur, et (optionnel) la limite affichée entre parenthèses.
METRIC_PATTERN = re.compile(
    rf"\[CONVERGENCE\].*?\b({'|'.join(CRITERIA)})\b\s*\[[^\]]*\]:\s*({NUMBER})"
    rf"(?:\s*\(limit\s+({NUMBER})\))?",
    re.IGNORECASE,
)
ITER_PATTERN = re.compile(r"\|\s*Iteration\s+(\d+)\b")
MAXLP_PATTERN = re.compile(rf"Current maximum log-posterior:\s*({NUMBER})", re.IGNORECASE)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}

def _to_float(raw: str | None) -> float:
    if raw is None or raw.lower() == "nan":
        return float("nan")
    return float(raw)


def parse_convergence_metrics(text: str) -> dict[str, list[float]]:
    """Retourne, pour chaque bloc de convergence, valeurs et limites des 3 critères.

    Clés du dictionnaire : "Iteration", puis pour chaque critère "<nom>" (valeur)
    et "<nom>_limit" (limite affichée dans le log, qui varie pour CorrectCounter).
    Un critère absent d'un bloc (ex. log coupé par un crash) vaut nan.
    """
    records: list[dict] = []
    current_iter: int | None = None
    record: dict | None = None
    # Dernier maximum de log-posterior vu pour chaque itération
    max_logpost: dict[int | None, float] = {}

    for line in text.splitlines():
        iter_match = ITER_PATTERN.search(line)
        if iter_match:
            current_iter = int(iter_match.group(1))
            continue

        maxlp_match = MAXLP_PATTERN.search(line)
        if maxlp_match:
            max_logpost[current_iter] = _to_float(maxlp_match.group(1))
            continue

        match = METRIC_PATTERN.search(line)
        if not match:
            continue

        name = CANON[match.group(1).lower()]
        # Nouveau bloc dès qu'un critère déjà vu réapparaît.
        if record is None or name in record["values"]:
            record = {
                "iteration": current_iter if current_iter is not None else len(records) + 1,
                "values": {},
                "limits": {},
            }
            records.append(record)
        record["values"][name] = _to_float(match.group(2))
        record["limits"][name] = _to_float(match.group(3))

    data: dict[str, list[float]] = {"Iteration": [r["iteration"] for r in records]}
    for name in CRITERIA:
        data[name] = [r["values"].get(name, float("nan")) for r in records]
        data[f"{name}_limit"] = [r["limits"].get(name, float("nan")) for r in records]
    data["MaxLogPosterior"] = [
        max_logpost.get(r["iteration"], float("nan")) for r in records
    ]
    return data


def satisfied(values: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Vrai si valeur < limite (nan -> Faux)."""
    with np.errstate(invalid="ignore"):
        return values < limits


def plot_metrics(data: dict[str, list[float]]) -> None:
    iters = np.array(data["Iteration"], dtype=float)

    # (nom, couleur, marqueur, échelle y)
    specs = [
        ("CorrectCounter", "tab:blue", "o", "log"),
        ("GaussianKL", "tab:red", "^", "log"),
        ("TrainAlignment", "tab:green", "s", "linear"),
    ]

    fig, axes = plt.subplots(len(specs) , 1, figsize=(9, 13), sharex=True)

    for ax, (name, color, marker, yscale) in zip(axes, specs):
        values = np.array(data[name], dtype=float)
        limits = np.array(data[f"{name}_limit"], dtype=float)
        ok = satisfied(values, limits)
        bad = ~ok & np.isfinite(values)
        colors = ['red' if bad_value else 'green' for bad_value in bad]

        ax.scatter(iters, values, c=colors, label=name, s=20, linewidths=1.2)
        #ax.plot(iters, values, color=color, marker=marker, lw=1.2, linestyle='None', label=name)
        ax.step(iters, limits, where="mid", color="black", ls="--", lw=1.2, label="limite")
        '''
        if bad.any():
            ax.scatter(
                iters[bad], values[bad], s=140, facecolors="none",
                edgecolors="red", linewidths=2, zorder=5, label="limite dépassée",
            )
        '''

        ax.set_yscale(yscale)
        if name == "TrainAlignment":
            ax.set_ylim(0, 1.05)
        ax.set_ylabel(name)
        n_ok = int(ok.sum())
        ax.set_title(
            f"{name} : satisfait si valeur < limite ({n_ok}/{len(ok)} itérations)",
            fontsize=10,
        )
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=8)



    axes[-1].set_xlabel("Itération")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("Critères de convergence GPry", fontsize=12)
    fig.tight_layout()
    plt.show()



def plot_convergence(slurm_out_path: Path) -> None:
    '''Parse a GPry log file and plot convergence metrics.
    Args:
        slurm_out_path: Path to the GPry log file (e.g., slurm-*.out)
    '''
    if type(slurm_out_path) is str:
        slurm_out_path = Path(slurm_out_path)

    content = slurm_out_path.read_text(encoding="utf-8", errors="replace")
    data = parse_convergence_metrics(content)

    if not data["Iteration"]:
        sys.exit("Aucune ligne [CONVERGENCE] trouvée dans le log.")


    plot_metrics(data)



def main():
    """Entry point for the clgpry-plot command-line tool."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: clgpry-plot <loglike_values.npy> [output_path]")
        sys.exit(1)

    loglike_values_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "loglike_histogram.png"

    save_loglike_histogram(loglike_values_path, output_path=output_path)

