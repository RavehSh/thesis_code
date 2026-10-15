import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, Mapping, Optional


def linear_regression_coefficients(X, Y) -> tuple:
    """
    Fit Y = a*X + b while ignoring Nans.
    :return:
    (a,b)
    """
    valid = pd.concat([X, Y], axis=1).dropna()

    if len(valid) < 2:
        return np.nan, np.nan  # Not enough points for regression

    x = valid.iloc[:, 0]
    y = valid.iloc[:, 1]
    return np.polyfit(x, y, 1)


def plot_heatmap(df, title, vmin=-1, vmax=1, show_values=True, label="Correlation"):
    plt.imshow(df, cmap='coolwarm', vmin=vmin, vmax=vmax)
    plt.colorbar(label=label)
    plt.xticks(ticks=range(len(df)), labels=df.columns, rotation=90)
    plt.yticks(ticks=range(len(df)), labels=df.index)
    plt.title(title)
    plt.tight_layout()
    if show_values:
        for i in range(df.shape[0]):  # row index
            for j in range(df.shape[1]):  # column index
                plt.text(
                    j,  # x-position (column)
                    i,  # y-position (row)
                    f"{df.iloc[i, j]:.3f}",
                    ha="center", va="center",
                    fontsize=7, color="black"
                )


def get_conditioned_variable(X, Y):
    """
    calculate Y|X: assuming Y = a*X + b + res - return res
    :return: res
    """
    a, b = linear_regression_coefficients(X, Y)
    return Y - (a*X + b)


def get_conditioned_df(df: pd.DataFrame, conditioned_on: str, columns=None) -> pd.DataFrame:
    if columns is None:
        columns = df.columns

    suffix = f"|{conditioned_on}"
    conditioned_df = pd.DataFrame(index=df.index)
    for col in columns:
        if col != conditioned_on:
            conditioned_df[col + suffix] = get_conditioned_variable(df[conditioned_on], df[col])

    return conditioned_df


def get_correlation_matrix(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """
    get correlation matrix
    :param df: dataframe
    :param cols: columns to calculate correlation matrix on; by default take all columns
    :return:
    """
    if cols is None:
        cols = df.columns
    return df[cols].corr()


def bootstrap(data, f, n_iter=1000, random_state=None) -> Tuple[dict, np.ndarray]:
    """
    Bootstrap the empirical distribution of f(data) by resampling data with replacement.
    :param data: array-like, or tuple/list of equal-length array-likes (resampled with shared indices,
    so paired relationships like df[x], df[y] are preserved)
    :param f: callable applied to the resampled data each iteration, returning a scalar,
    e.g. lambda x, y: np.corrcoef(x, y)[0, 1]
    :param n_iter: number of bootstrap iterations
    :param random_state: seed or np.random.Generator for reproducibility
    :return: (summary, distribution) where summary is a dict with mean, std and percentiles
    [2.5, 25, 50, 75, 97.5], and distribution is the array of f evaluated on each resample
    """
    arrays = data if isinstance(data, (tuple, list)) else (data,)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])

    rng = np.random.default_rng(random_state)
    distribution = np.empty(n_iter)

    for i in range(n_iter):
        while True:
            idx = rng.integers(0, n, size=n)
            resampled = [a[idx] for a in arrays]
            val = f(*resampled)

            # Resampling if NAN
            if not np.isnan(val):
                distribution[i] = val
                break

    percentiles = np.percentile(distribution, [2.5, 25, 50, 75, 97.5])
    summary = {
        "mean": distribution.mean(),
        "std": distribution.std(),
        "p2.5": percentiles[0],
        "p25": percentiles[1],
        "p50": percentiles[2],
        "p75": percentiles[3],
        "p97.5": percentiles[4],
    }

    return summary, distribution


def bootstrap_correlation(x, y, n_iter=1000, random_state=None) -> Tuple[dict, np.ndarray]:
    """
    A wrapper for the bootstrap function, to run specifically for corr(x,y)
    :param x: 1st array
    :param y: 2nd array
    :param n_iter: number of bootstrap itterations
    :return: (summary, distribution) where summary is a dict with mean, std and percentiles
    [2.5, 25, 50, 75, 97.5], and distribution is the array of corr(x*,y*) evaluated on each resample
    """
    return bootstrap([x, y], f=lambda x, y: np.corrcoef(x, y)[0, 1],
                     n_iter=n_iter, random_state=random_state)


def plot_boxplot(
        distribution,
        position: float = 0,
        width: float = 0.6,
        ax=None,
        true_value: Optional[float] = None,
        color: Optional[str] = None,
        label: Optional[str] = None,
        show_outliers=False
):
    """
    Box plot of a single bootstrap (or other) distribution.
    :param distribution: array of samples, e.g. the distribution returned by bootstrap()
    :param position: x position to draw the box at
    :param width: box width
    :param ax: existing Axes to draw on (a new figure is created if None)
    :param true_value: optional reference value, drawn as a short dashed marker spanning
    just this box's width
    :param color: optional box (and true-value marker) color
    :param label: optional legend label for this box
    :param show_outliers: choose weather to show outliers beyond whiskers
    :return: the Axes drawn on
    """
    if ax is None:
        _, ax = plt.subplots()

    bp = ax.boxplot(np.asarray(distribution), positions=[position], widths=width, patch_artist=True,
                    manage_ticks=False, showfliers=show_outliers)
    for median in bp["medians"]:
        median.set_color("black")
    if color is not None:
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
    if label is not None:
        bp["boxes"][0].set_label(label)
    if true_value is not None:
        ax.hlines(
            true_value, position - width/2, position + width/2,
            colors="white", linestyles="--",
        )
    return ax


def plot_boxplot_groups(
        distributions_by_group: Mapping[str, Mapping[str, np.ndarray]],
        true_values: Optional[Mapping[str, Mapping[str, float]]] = None,
        x_values: Optional[Mapping[str, float]] = None,
        box_width: float = 0.6,
        box_spacing: Optional[float] = None,
        ax=None,
        show_outliers=False,
):
    """
    Grouped box plot built out of plot_boxplot: one group of boxes per dataset, one box per
    category within each group, colored consistently per category across groups with one
    legend entry per category.

    :param distributions_by_group: nested dict {group_label: {category_label: distribution}}
    :param true_values: optional, same nested shape as distributions_by_group -- a missing
    group, a missing category, or the whole argument may be None; boxes with no known true
    value simply get no reference marker
    :param x_values: optional {group_label: x position}. If given, the x axis is a normal numeric
    axis showing these values (group labels are not used as tick labels). If omitted, groups sit
    at evenly spaced integer positions in insertion order, labeled by group name. Since x_values
    can be arbitrary/uneven, choose box_width/box_spacing small enough relative to how close your
    groups actually are -- overlap between groups is not auto-detected.
    :param box_width: width of each individual box
    :param box_spacing: spacing between adjacent boxes within a group (defaults to box_width * 1.1)
    :param ax: existing Axes to draw on (a new figure is created if None)
    :param show_outliers: choose weather to show outliers beyond whiskers
    :return: the Axes drawn on
    """
    if ax is None:
        _, ax = plt.subplots()

    group_names = list(distributions_by_group.keys())
    category_names = list(next(iter(distributions_by_group.values())).keys())
    n_categories = len(category_names)
    box_spacing = box_width*1.1 if box_spacing is None else box_spacing

    group_positions = (
        {group: float(i) for i, group in enumerate(group_names)}
        if x_values is None
        else dict(x_values)
    )

    offsets = (np.arange(n_categories) - (n_categories - 1)/2)*box_spacing
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for cat_idx, category in enumerate(category_names):
        color = colors[cat_idx%len(colors)]
        for group_idx, group in enumerate(group_names):
            distribution = distributions_by_group[group].get(category)
            if distribution is None:
                continue
            true_value = None
            if true_values is not None:
                true_value = true_values.get(group, {}).get(category)
            plot_boxplot(
                distribution,
                position=group_positions[group] + offsets[cat_idx],
                width=box_width,
                ax=ax,
                true_value=true_value,
                color=color,
                label=category if group_idx == 0 else None,
                show_outliers=show_outliers,
            )

    # With explicit x_values the x axis is a normal numeric axis; otherwise label groups by name
    if x_values is None:
        ax.set_xticks([group_positions[group] for group in group_names])
        ax.set_xticklabels(group_names)
    ax.legend()
    return ax


def plot_interval(
        distribution,
        position: float = 0,
        ax=None,
        true_value: Optional[float] = None,
        color: Optional[str] = None,
        label: Optional[str] = None,
        center: str = "median",
        interval: Tuple[float, float] = (2.5, 97.5),
        capsize: float = 4,
        marker_size: float = 7,
        true_value_width: float = 0.15,
):
    """
    Point-with-interval plot of a single bootstrap (or other) distribution: a colored point at
    the center, with error bars spanning a percentile interval (95% by default).
    :param distribution: array of samples, e.g. the distribution returned by bootstrap()
    :param position: x position to draw the point at
    :param ax: existing Axes to draw on (a new figure is created if None)
    :param true_value: optional reference value, drawn as a short dashed marker centered on position
    :param color: optional point/error bar color
    :param label: optional legend label
    :param center: "median" or "mean" - what the point shows
    :param interval: (lower, upper) percentiles of the error bars
    :param capsize: size of the error bar caps (points)
    :param marker_size: size of the center point (points)
    :param true_value_width: total x-width of the true-value marker
    :return: the Axes drawn on
    """
    if ax is None:
        _, ax = plt.subplots()

    samples = np.asarray(distribution)
    if center == "median":
        point = np.median(samples)
    elif center == "mean":
        point = np.mean(samples)
    else:
        raise ValueError(f"center must be 'median' or 'mean', got {center!r}")

    low, high = np.percentile(samples, interval)
    ax.errorbar(
        position, point, yerr=[[point - low], [high - point]],
        fmt="o", color=color, markersize=marker_size, capsize=capsize, label=label,
    )
    if true_value is not None:
        ax.hlines(
            true_value, position - true_value_width/2, position + true_value_width/2,
            colors="black", linestyles="--",
        )
    return ax


def plot_interval_groups(
        distributions_by_group: Mapping[str, Mapping[str, np.ndarray]],
        true_values: Optional[Mapping[str, Mapping[str, float]]] = None,
        x_values: Optional[Mapping[str, float]] = None,
        point_spacing: float = 0.2,
        ax=None,
        center: str = "median",
        interval: Tuple[float, float] = (2.5, 97.5),
):
    """
    Grouped interval plot built out of plot_interval - the error-bar counterpart of
    plot_boxplot_groups: one group of points per dataset, one point per category within each
    group, colored consistently per category across groups with one legend entry per category.

    :param distributions_by_group: nested dict {group_label: {category_label: distribution}}
    :param true_values: optional, same nested shape as distributions_by_group -- a missing
    group, a missing category, or the whole argument may be None; points with no known true
    value simply get no reference marker
    :param x_values: optional {group_label: x position}. If given, the x axis is a normal numeric
    axis showing these values (group labels are not used as tick labels). If omitted, groups sit
    at evenly spaced integer positions in insertion order, labeled by group name. Overlap between
    groups is not auto-detected, so keep point_spacing small relative to how close your groups are.
    :param point_spacing: spacing between adjacent points within a group
    :param ax: existing Axes to draw on (a new figure is created if None)
    :param center: "median" or "mean" - what each point shows
    :param interval: (lower, upper) percentiles of the error bars
    :return: the Axes drawn on
    """
    if ax is None:
        _, ax = plt.subplots()

    group_names = list(distributions_by_group.keys())
    category_names = list(next(iter(distributions_by_group.values())).keys())
    n_categories = len(category_names)

    group_positions = (
        {group: float(i) for i, group in enumerate(group_names)}
        if x_values is None
        else dict(x_values)
    )

    offsets = (np.arange(n_categories) - (n_categories - 1)/2)*point_spacing
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for cat_idx, category in enumerate(category_names):
        color = colors[cat_idx%len(colors)]
        labeled = False
        for group in group_names:
            distribution = distributions_by_group[group].get(category)
            if distribution is None:
                continue
            true_value = None
            if true_values is not None:
                true_value = true_values.get(group, {}).get(category)
            plot_interval(
                distribution,
                position=group_positions[group] + offsets[cat_idx],
                ax=ax,
                true_value=true_value,
                color=color,
                label=None if labeled else category,
                center=center,
                interval=interval,
                true_value_width=point_spacing*0.8,
            )
            labeled = True

    # With explicit x_values the x axis is a normal numeric axis; otherwise label groups by name
    if x_values is None:
        ax.set_xticks([group_positions[group] for group in group_names])
        ax.set_xticklabels(group_names)
    ax.legend()
    return ax


def get_linreg_matrices(df: pd.DataFrame, x_cols=None, y_cols=None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if x_cols is None:
        x_cols = df.columns
    if y_cols is None:
        y_cols = df.columns

    slopes = pd.DataFrame(columns=y_cols, index=x_cols, dtype=float)
    intercepts = pd.DataFrame(columns=y_cols, index=x_cols, dtype=float)

    for x in x_cols:
        for y in y_cols:
            a, b = linear_regression_coefficients(df[x], df[y])
            # Each row has the same "y" - e.g. to see the slopes for Ld = (), look at the row of Ld.
            slopes.loc[y, x] = a
            intercepts.loc[y, x] = b

    return slopes, intercepts
