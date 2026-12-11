import numpy as np
import matplotlib.pyplot as plt
import pytest
from pathlib import Path

from clgpry import plot


def test_parse_gpr_kernel_extracts_power_and_scales(tmp_path):
    """Test parsing kernel values from log file content."""
    log_content = """
Previous parameters: [0.1, 0.2]
Current GPR kernel: 3**2 * RBF(length_scale=[1.0, 0.5, 2.0])
Next step...
"""
    log_file = tmp_path / "test.log"
    log_file.write_text(log_content)

    coefficients, length_scales = plot.parse_gpr_kernel(log_file)

    assert len(coefficients) == 1
    assert coefficients[0] == 9.0
    assert len(length_scales) == 1
    np.testing.assert_array_almost_equal(length_scales[0], [1.0, 0.5, 2.0])


def test_parse_gpr_kernel_handles_multiple_kernel_lines(tmp_path):
    """Test parsing multiple kernel occurrences from log file."""
    log_content = """
Current GPR kernel: 2**2 * RBF(length_scale=[0.5, 1.5])
Iteration 1 complete
Current GPR kernel: 4**2 * RBF(length_scale=[0.3, 0.8, 1.2])
Iteration 2 complete
"""
    log_file = tmp_path / "test.log"
    log_file.write_text(log_content)

    coefficients, length_scales = plot.parse_gpr_kernel(log_file)

    assert len(coefficients) == 2
    np.testing.assert_array_almost_equal(coefficients, [4.0, 16.0])
    assert len(length_scales) == 2
    # length_scales is now a list of lists (not a 2D array)
    np.testing.assert_array_almost_equal(length_scales[0], [0.5, 1.5])
    np.testing.assert_array_almost_equal(length_scales[1], [0.3, 0.8, 1.2])


def test_parse_gpr_kernel_handles_missing_components(tmp_path):
    """Test parsing file with no kernel lines."""
    log_content = "No kernel values in this log"
    log_file = tmp_path / "test.log"
    log_file.write_text(log_content)

    coefficients, length_scales = plot.parse_gpr_kernel(log_file)

    assert len(coefficients) == 0
    assert len(length_scales) == 0


def test_plot_gpr_kernel_displays_and_saves_plot(monkeypatch, tmp_path):
    """Test that plot_gpr_kernel creates plots and shows them."""
    log_content = "Current GPR kernel: 5**2 * RBF(length_scale=[1.0, 2.0])"
    log_file = tmp_path / "kernel.log"
    log_file.write_text(log_content)

    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))

    plot.plot_gpr_kernel(log_content, output_file=str(tmp_path / "kernel.png"))

    assert shown == [True]


def test_save_loglike_histogram_reads_values_and_writes_image(tmp_path, capsys):
    """Test that histogram is created and output info is printed."""
    values_path = tmp_path / "values.npy"
    output_path = tmp_path / "histogram.png"
    np.save(values_path, np.array([-1.0, -2.0, -np.inf]))

    result = plot.save_loglike_histogram(
        str(values_path), output_path=str(output_path), bins=4
    )

    assert result is None
    assert output_path.exists()
    captured = capsys.readouterr().out
    assert "Error values (-inf): 1" in captured or "Failed evaluations (-inf): 1" in captured


def test_save_loglike_histogram_internal_returns_output_path(tmp_path, capsys):
    """Test that _save_loglike_histogram returns the output path."""
    output_path = tmp_path / "histogram.png"

    result = plot._save_loglike_histogram(
        np.array([np.inf, -np.inf]), output_path=str(output_path)
    )

    assert result == str(output_path)
    assert output_path.exists()
    captured = capsys.readouterr().out
    assert "Error values (-inf): 2" in captured or "Failed evaluations (-inf): 2" in captured


def test_plot_main_uses_optional_output_argument(monkeypatch):
    calls = []
    monkeypatch.setattr(plot, "save_loglike_histogram", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr("sys.argv", ["clgpry-plot", "values.npy", "custom.png"])

    plot.main()

    assert calls == [(("values.npy",), {"output_path": "custom.png"})]


def test_plot_main_requires_input_file(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["clgpry-plot"])

    with pytest.raises(SystemExit) as exc:
        plot.main()

    assert exc.value.code == 1
    assert "Usage: clgpry-plot" in capsys.readouterr().out
