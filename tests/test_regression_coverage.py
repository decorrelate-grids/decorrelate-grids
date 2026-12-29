import sys

import numpy as np
import pytest
import xarray as xr

from decorrelategrids import main
from decorrelategrids.rollinglinreg import regression


def grids():
    b = xr.DataArray(
        np.arange(9.0).reshape(3, 3),
        coords={"y": [0, 1, 2], "x": [0, 1, 2]},
    )
    return 2.5 + 0.01 * b, b


@pytest.mark.parametrize("options", [{}, {"global_regression": True}, {"n_processes": 2}])
def test_response_is_a(options):
    a, b = grids()
    # Use more than one centre so that two workers actually run.
    a, b = [xr.concat([grid, grid], dim="x").assign_coords(x=np.arange(6))
            for grid in (a, b)]
    out = regression(a, b, window_halfwidth_x=1, **options)
    for key, value in (("c0", 2.5), ("c1", 0.01)):
        np.testing.assert_allclose(out[key][key].values[1, 1:-1], value)


@pytest.mark.parametrize("global_fit", [False, True])
def test_minpoints_uses_pairs_and_keeps_counts(global_fit):
    a, b = grids()
    a[0, 0] = np.nan
    b[2, 2] = np.nan
    options = dict(window_halfwidth_x=1, global_regression=global_fit)
    out = regression(a, b, minpoints=8, **options)
    for key in ("c0", "c1", "rv", "pv", "se", "ie"):
        assert np.isnan(out[key][key].values[1, 1])
    assert out["np"]["np"].values[1, 1] == 7
    assert out["nr"]["nr"].values[1, 1] == pytest.approx(7 / 9)
    out = regression(a, b, minpoints=7, **options)
    assert out["c1"]["c1"].values[1, 1] == pytest.approx(0.01)


def test_constant_predictor_and_invalid_cutoff():
    a, b = grids()
    out = regression(a, b * 0, window_halfwidth_x=1)
    assert np.isnan(out["c1"]["c1"].values[1, 1])
    assert out["np"]["np"].values[1, 1] == 9
    with pytest.raises(ValueError, match="minpoints"):
        regression(a, b, window_halfwidth_x=1, minpoints=1)


def test_cli_minpoints(tmp_path, monkeypatch):
    a, b = grids()
    a[0, 0] = np.nan
    monkeypatch.chdir(tmp_path)
    a.to_netcdf("a.grd")
    b.to_netcdf("b.grd")
    monkeypatch.setattr(sys, "argv", [
        "decorrelategrids", "a.grd", "b.grd", "1",
        "--minpoints", "9", "--split_out_files",
    ])
    main()
    assert np.isnan(xr.load_dataarray("a_linreg_c1.grd").values[1, 1])
    assert xr.load_dataarray("a_linreg_np.grd").values[1, 1] == 8


def test_noisy_response_is_not_the_inverse_of_the_reverse_fit():
    a, b = grids()
    a[0, 1] += 0.2
    out = regression(a, b, window_halfwidth_x=1)
    slope, intercept = np.polyfit(b.values.ravel(), a.values.ravel(), 1)
    assert out["c1"]["c1"].values[1, 1] == pytest.approx(slope)
    assert out["c0"]["c0"].values[1, 1] == pytest.approx(intercept)


def test_parallel_windows_honour_nondefault_threshold():
    a, b = grids()
    a, b = [xr.concat([grid, grid], dim="x").assign_coords(x=np.arange(6))
            for grid in (a, b)]
    a[0, 0] = np.nan
    out = regression(a, b, window_halfwidth_x=1, n_processes=2, minpoints=9)
    assert np.isnan(out["c1"]["c1"].values[1, 1])
    assert out["c1"]["c1"].values[1, 2] == pytest.approx(0.01)
