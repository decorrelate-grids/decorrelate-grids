#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compute a rolling-window linear regression on 2 grids.
"""
import multiprocessing as mp

import numpy as np
import xarray as xr
from scipy.stats import linregress


def wrap_linregress(a, b, minpoints=2):
    """
    Fit A = c0 + c1 * B on paired samples. Retain the sample count
    even when there are too few pairs or the predictor is constant.
    """
    paired = np.isfinite(a) & np.isfinite(b)
    count = np.count_nonzero(paired)
    x = b[paired]
    if count < minpoints or x.min() == x.max():
        return {
            'c0': np.nan, 'c1': np.nan,
            'rv': np.nan, 'pv': np.nan,
            'c0_stderr': np.nan, 'c1_stderr': np.nan,
            'no_nan_count': count}

    result = linregress(x=x, y=a[paired])
    return {
        'c0': result.intercept, 'c1': result.slope,
        'rv': result.rvalue, 'pv': result.pvalue,
        'c0_stderr': result.intercept_stderr, 'c1_stderr': result.stderr,
        'no_nan_count': count}


def rolling_linregress(a, b, e_i, hw_y_i, hw_x_i, minpoints=2):
    """
    Perform the window extraction and call the linear regression wrapper on the subarray (rolling window).

    Parameters
    ----------
    a : numpy.ndarray
        Array of the dependent variable A (A = f(B))
    b : numpy.ndarray
        Array of the independent variable B
    e_i : tuple
        A tuple of two integers representing the central coordinates (row, column) of the submatrices
    hw_y_i : int
        Half-width along y (rows)
    hw_x_i : int
        Half-width along x (columns)
    minpoints : int
        Minimum number of finite pairs required to fit a window.

    Returns
    -------
    tuple
        A tuple with regression results (A = c0 + c1 * B) and statistics
        c0 : float
            Intercept of the linear regression
        c1 : float
            Slope of the linear regression
        rv : float
            r-value: Pearson correlation coefficient.
        pv : float
            p-value: two-sided p-value for a hypothesis test where the null hypothesis is that the slope is zero.
        c0_stderr : float
            Standard error of the intercept.
        c1_stderr : float
            Standard error of the slope.
        w_no_nan_count : int
            Count of finite pairs in the window
    """
    w_a = a[e_i[0] - hw_y_i: e_i[0] + hw_y_i + 1, e_i[1] - hw_x_i: e_i[1] + hw_x_i + 1]
    w_b = b[e_i[0] - hw_y_i: e_i[0] + hw_y_i + 1, e_i[1] - hw_x_i: e_i[1] + hw_x_i + 1]

    r = wrap_linregress(a=w_a, b=w_b, minpoints=minpoints)

    return r["c0"], r["c1"], r["rv"], r["pv"], r["c0_stderr"], r["c1_stderr"], r["no_nan_count"]


def regression(A, B, window_halfwidth_x=None, window_halfwidth_y=None,
               edge_width_x_i=0, edge_width_y_i=0,
               global_regression=False, out_history=None, small_scale_n=None, n_processes=1,
               minpoints=2):
    """
    Call the rolling regression, provided with the two dataarrays,
    windowing and edge parameters, number of processes.
    minpoints is the minimum number of finite pairs for a local or global fit.
    Counts and ratios remain available when the fit is undefined.
    """

    if window_halfwidth_x is None:
        raise ValueError()
    if window_halfwidth_y is None:
        window_halfwidth_y = window_halfwidth_x

    if not isinstance(minpoints, (int, np.integer)) or minpoints < 2:
        raise ValueError("minpoints must be an integer of at least 2")

    # assert for same sampling on A, B grids
    if not np.all(np.isclose(A.x.values, B.x.values)):
        raise ValueError("Sampling along x in A, B grids is not equal")
    if not np.all(np.isclose(A.y.values, B.y.values)):
        raise ValueError("Sampling along y in A, B grids is not equal")

    # grid intervals: assert for (close) equality of min and max interval
    # testing grid A is enough, since we already tested for 'same sampled coords'

    A_x_int = np.diff(A.x.values)
    A_x_int_range = (A_x_int.min(), A_x_int.max())
    if not np.isclose(A_x_int_range[0], A_x_int_range[1]):
        raise ValueError("Grid sampling along x is not constant")

    A_y_int = np.diff(A.y.values)
    A_y_int_range = (A_y_int.min(), A_y_int.max())
    if not np.isclose(A_y_int_range[0], A_y_int_range[1]):
        raise ValueError("Grid sampling along y is not constant")

    # dict of xr.DataArray for each of regression results
    # same shape as data in A
    # NaN-filled -> not assigned nodes will stay NaN
    # TODO: use a single dataset with all the output variables
    # it can be then used in gmt using the filename?variable notation
    out_titles = {
        "c0": "Regression intercept",
        "c1": "Regression slope",
        "rv": "r-value of regression",
        "pv": "p-value of regression",
        "se": "Standard error of slope",
        "ie": "Standard error of intercept",
        "np": "Number of finite pairs in rolling regression window",
        "nr": "Ratio of finite pairs and total number of points in window",
    }
    out = {}
    for key, value in out_titles.items():
        out[key] = xr.Dataset(
            data_vars={key: (["y", "x"], np.full(A.shape, np.nan))},
            coords=dict(
                x=(["x"], A.x.values),
                y=(["y"], A.y.values),
            ),
            attrs={"title": value, "history": out_history},
        )

    if not global_regression:
        # grid intervals
        x_int = A_x_int_range[0]
        y_int = A_y_int_range[0]

        # window half width from units to number-of-nodes
        window_halfwidth_x_i = round(window_halfwidth_x / x_int)
        window_halfwidth_y_i = round(window_halfwidth_y / y_int)

        # number of grid elements to be discarded at the edges
        edge_fullwidth_x_i = edge_width_x_i + window_halfwidth_x_i
        edge_fullwidth_y_i = edge_width_y_i + window_halfwidth_y_i

        # create a "discard this element mask"
        # mask non-finite elements in A or B
        discard = ~np.isfinite(A) | ~np.isfinite(B)
        # mask edge elements
        # x, left edge
        discard[:, 0:edge_fullwidth_x_i] = True
        # x, right edge
        discard[:, -edge_fullwidth_x_i:] = True
        # y, bottom edge
        discard[0:edge_fullwidth_y_i, :] = True
        # y, top edge
        discard[-edge_fullwidth_y_i:, :] = True

        # get indices in a (m, n) fashion of not-to-be-discarded points
        # to center each rolling linreg on
        valid_elements_idx = np.argwhere(np.logical_not(discard.values))

        if small_scale_n is not None:
            valid_elements_idx = valid_elements_idx[:small_scale_n, :]

        # number of elements in window, used for ratio of non-NaN samples in window
        window_size = (window_halfwidth_x_i * 2 + 1) * (window_halfwidth_y_i * 2 + 1)

        # avoid more processes than window centers
        if len(valid_elements_idx) < n_processes:
            n_processes = len(valid_elements_idx)

        if n_processes == 1:
            for element in valid_elements_idx:
                (
                    out["c0"]["c0"][element[0], element[1]],
                    out["c1"]["c1"][element[0], element[1]],
                    out["rv"]["rv"][element[0], element[1]],
                    out["pv"]["pv"][element[0], element[1]],
                    out["ie"]["ie"][element[0], element[1]],
                    out["se"]["se"][element[0], element[1]],
                    out["np"]["np"][element[0], element[1]]) = rolling_linregress(
                    a=A.to_numpy(), b=B.to_numpy(), e_i=element,
                    hw_x_i=window_halfwidth_x_i,
                    hw_y_i=window_halfwidth_y_i, minpoints=minpoints)
        else:
            pool = mp.Pool(n_processes)
            for element in valid_elements_idx:
                (
                    out["c0"]["c0"][element[0], element[1]],
                    out["c1"]["c1"][element[0], element[1]],
                    out["rv"]["rv"][element[0], element[1]],
                    out["pv"]["pv"][element[0], element[1]],
                    out["ie"]["ie"][element[0], element[1]],
                    out["se"]["se"][element[0], element[1]],
                    out["np"]["np"][element[0], element[1]]) = pool.apply(
                    rolling_linregress,
                    kwds={
                        'a': A.to_numpy(), 'b': B.to_numpy(), 'e_i': element,
                        'hw_x_i': window_halfwidth_x_i,
                        'hw_y_i': window_halfwidth_y_i, 'minpoints': minpoints})

        # no_nan : window size ratio
        out["nr"]["nr"] = out["np"]["np"] / window_size
    else:  # global regression
        r = wrap_linregress(a=A.to_numpy(), b=B.to_numpy(), minpoints=minpoints)
        # no_nan : global size ratio
        no_nan_ratio = r["no_nan_count"] / A.size
        out_shape = A.shape
        out["c0"]["c0"] = (["y", "x"], np.full(shape=out_shape, fill_value=r["c0"]))
        out["c1"]["c1"] = (["y", "x"], np.full(shape=out_shape, fill_value=r["c1"]))
        out["rv"]["rv"] = (["y", "x"], np.full(shape=out_shape, fill_value=r["rv"]))
        out["pv"]["pv"] = (["y", "x"], np.full(shape=out_shape, fill_value=r["pv"]))
        out["ie"]["ie"] = (["y", "x"], np.full(shape=out_shape, fill_value=r["c0_stderr"]))
        out["se"]["se"] = (["y", "x"], np.full(shape=out_shape, fill_value=r["c1_stderr"]))
        out["np"]["np"] = (["y", "x"], np.full(shape=out_shape, fill_value=r["no_nan_count"]))
        out["nr"]["nr"] = (["y", "x"], np.full(shape=out_shape, fill_value=no_nan_ratio))

    return out
