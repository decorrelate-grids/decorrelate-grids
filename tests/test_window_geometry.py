import numpy as np
import pytest
import xarray as xr

from decorrelategrids.rollinglinreg import regression


def grids():
    a = xr.DataArray(
        np.arange(35.0).reshape(5, 7),
        coords={"y": np.arange(5) * 3, "x": np.arange(7) * 2},
    )
    return a, a ** 2 + 1


@pytest.mark.parametrize("axes", [("x",), ("y",), ("x", "y")])
def test_reversing_coordinates_preserves_fits(axes):
    a, b = grids()
    a[1, 2] = np.nan
    options = dict(window_halfwidth_x=4, window_halfwidth_y=3)
    expected = regression(a, b, **options)
    flip = {axis: slice(None, None, -1) for axis in axes}
    actual = regression(a.isel(flip), b.isel(flip), **options)
    assert np.isfinite(expected["c1"]["c1"]).sum() == 8
    for key in expected:
        xr.testing.assert_allclose(actual[key].isel(flip), expected[key])


@pytest.mark.parametrize("hx, hy, n", [(0, 3, 21), (2, 0, 25)])
def test_single_column_or_row_window(hx, hy, n):
    a, b = grids()
    out = regression(a, b, window_halfwidth_x=hx, window_halfwidth_y=hy)
    assert np.isfinite(out["c1"]["c1"]).sum() == n


def test_no_centres_does_not_create_an_empty_pool():
    a, b = grids()
    for workers in (1, 2):
        out = regression(a, b, window_halfwidth_x=100, n_processes=workers)
        for key in out:
            assert out[key][key].isnull().all()


@pytest.mark.parametrize("width", [-1, np.inf, np.nan])
def test_invalid_width(width):
    a, b = grids()
    with pytest.raises(ValueError, match="halfwidth"):
        regression(a, b, window_halfwidth_x=width)


def test_zero_spacing():
    a, b = grids()
    with pytest.raises(ValueError, match="spacing"):
        regression(a.assign_coords(y=np.zeros(5)), b.assign_coords(y=np.zeros(5)),
                   window_halfwidth_x=2)


@pytest.mark.parametrize("error", ["order", "shape", "singleton"])
def test_invalid_geometry(error):
    a, b = grids()
    if error == "order":
        a, b = a.T, b.T
    elif error == "shape":
        b = b.isel(x=slice(1, None))
    else:
        a, b = a[:1], b[:1]
    with pytest.raises(ValueError, match="dimensions|spacing"):
        regression(a, b, window_halfwidth_x=2)


def test_unsigned_descending_axis():
    a, b = grids()
    coords = np.arange(6, -1, -1, dtype=np.uint16)
    out = regression(a.assign_coords(x=coords), b.assign_coords(x=coords),
                     window_halfwidth_x=1, window_halfwidth_y=3)
    assert np.isfinite(out["c1"]["c1"]).sum() == 15
