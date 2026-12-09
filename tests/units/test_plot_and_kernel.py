import numpy as np
import matplotlib.pyplot as plt
import pytest

from clgpry import parse_gpr_kernel as kernel
from clgpry import plot


def test_parse_gpr_kernel_extracts_power_and_scales():
    parsed = kernel.parse_gpr_kernel(
        "Current GPR kernel: 3**2 * RBF(length_scale=[1.0, 0.5, 2])"
    )

    assert parsed == {
        "coefficient": 9.0,
        "coefficient_expr": "3.0**2.0",
        "length_scales": [1.0, 0.5, 2.0],
        "n_parameters": 3,
    }


def test_parse_gpr_kernel_handles_missing_components_and_invalid_numbers():
    assert kernel.parse_gpr_kernel("no kernel values") == {}
    assert kernel.parse_gpr_kernel("4**2") == {
        "coefficient": 16.0,
        "coefficient_expr": "4.0**2.0",
    }
    with pytest.raises(ValueError):
        kernel.parse_gpr_kernel("RBF(length_scale=[one, 2])")


def test_plot_gpr_kernel_displays_and_saves_plot(monkeypatch, tmp_path):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))
    output = tmp_path / "kernel.png"

    parsed = kernel.plot_gpr_kernel(
        "5**2 * RBF(length_scale=[1, 2])", output_file=str(output)
    )

    assert parsed["coefficient"] == 25.0
    assert output.exists()
    assert shown == [True]


def test_plot_gpr_kernel_rejects_unparseable_line():
    with pytest.raises(ValueError, match="Could not parse kernel line"):
        kernel.plot_gpr_kernel("RBF without parameters")


def test_save_loglike_histogram_reads_values_and_writes_image(tmp_path, capsys):
    values_path = tmp_path / "values.npy"
    output_path = tmp_path / "histogram.png"
    np.save(values_path, np.array([-1.0, -2.0, -np.inf]))

    result = plot.save_loglike_histogram(
        str(values_path), output_path=str(output_path), bins=4
    )

    assert result is None
    assert output_path.exists()
    assert "Error values (-inf): 1" in capsys.readouterr().out


def test_save_loglike_histogram_internal_returns_output_path(tmp_path, capsys):
    output_path = tmp_path / "histogram.png"

    result = plot._save_loglike_histogram(
        np.array([np.inf, -np.inf]), output_path=str(output_path)
    )

    assert result == str(output_path)
    assert output_path.exists()
    assert "Error values (-inf): 2" in capsys.readouterr().out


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
