"""Parse and visualize GPR kernel parameters from log output."""

import re
import numpy as np
import matplotlib.pyplot as plt


def parse_gpr_kernel(kernel_line):
    """
    Parse a GPR kernel string to extract coefficient and length_scale values.

    Example input:
    "Current GPR kernel: 186**2 * RBF(length_scale=[1.14, 0.783, 0.151, 0.578, 1.97, 0.438, 0.577, 4.55])"

    Returns:
        dict: Contains 'coefficient' and 'length_scales' (list of floats)
    """
    result = {}

    # Extract coefficient (e.g., 186**2)
    coeff_match = re.search(r"(\d+)\*\*(\d+)", kernel_line)
    if coeff_match:
        base = float(coeff_match.group(1))
        exponent = float(coeff_match.group(2))
        result["coefficient"] = base**exponent
        result["coefficient_expr"] = f"{base}**{exponent}"

    # Extract length_scale values
    scales_match = re.search(r"length_scale=\[(.*?)\]", kernel_line)
    if scales_match:
        scales_str = scales_match.group(1)
        result["length_scales"] = [float(x.strip()) for x in scales_str.split(",")]
        result["n_parameters"] = len(result["length_scales"])

    return result


def plot_gpr_kernel(kernel_line, output_file=None):
    """
    Parse and plot the GPR kernel values.

    Args:
        kernel_line (str): The kernel log line to parse
        output_file (str): Optional path to save the plot
    """
    parsed = parse_gpr_kernel(kernel_line)

    if not parsed or "length_scales" not in parsed:
        raise ValueError("Could not parse kernel line")

    scales = parsed["length_scales"]
    n_params = parsed["n_parameters"]

    # Create figure with subplots
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Plot 1: Bar plot of length_scales
    ax1 = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, n_params))
    bars = ax1.bar(
        range(1, n_params + 1), scales, color=colors, alpha=0.7, edgecolor="black"
    )
    ax1.set_xlabel("Parameter Index", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Length Scale Value", fontsize=12, fontweight="bold")
    ax1.set_title("GPR Kernel Length Scale Values", fontsize=14, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.set_xticks(range(1, n_params + 1))

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, scales)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Plot 2: Line plot showing trends
    ax2 = axes[1]
    ax2.plot(
        range(1, n_params + 1),
        scales,
        marker="o",
        markersize=8,
        linewidth=2,
        color="darkblue",
        markerfacecolor="lightblue",
        markeredgecolor="darkblue",
        markeredgewidth=2,
    )
    ax2.set_xlabel("Parameter Index", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Length Scale Value", fontsize=12, fontweight="bold")
    ax2.set_title("GPR Kernel Length Scale Trend", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.set_xticks(range(1, n_params + 1))

    # Add statistics text box
    stats_text = f"""Kernel Statistics:
Coefficient: {parsed['coefficient_expr']} = {parsed['coefficient']:.0f}
n_parameters: {n_params}
Mean length_scale: {np.mean(scales):.3f}
Min length_scale: {np.min(scales):.3f}
Max length_scale: {np.max(scales):.3f}
Std Dev: {np.std(scales):.3f}"""

    fig.text(
        0.02,
        0.98,
        stats_text,
        transform=fig.transFigure,
        fontsize=11,
        verticalalignment="top",
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        print(f"Plot saved to: {output_file}")

    plt.show()

    return parsed


__all__ = ["parse_gpr_kernel", "plot_gpr_kernel"]
