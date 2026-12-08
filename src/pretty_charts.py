import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import matplotlib.dates as mdates
from lifelines import KaplanMeierFitter

palette = sns.color_palette("PuRd")
bicolor = sns.color_palette("PuRd", 2)

def symmetric_barplots(data, labels, title):
    max_val = max(map(max, data.values())) * 1.05
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True, gridspec_kw={'wspace': 0})

    for ax, (name, vals), pal in zip(axes, data.items(), bicolor):
        sns.barplot(x=vals, y=labels, ax=ax, color=pal)
        ax.set(title=name, xlabel="Count", xlim=(0, max_val))
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        sns.despine(ax=ax, left=True)

    sns.despine(ax=axes[0], left=False)
    axes[0].invert_xaxis()
    plt.suptitle(title)
    plt.show()


def timeline(data, title, interval = 2):
    fig, ax = plt.subplots(figsize=(12, 5))
    for (label, values), color in zip(data.items(), bicolor):
        sns.lineplot(data=values, x='day', y='count', ax=ax, label=label, color=color)

    xmin, xmax = ax.get_xlim()
    start_date = mdates.num2date(xmin).date()
    end_date = mdates.num2date(xmax).date()

    # Weekends highlighted
    for single_date in pd.date_range(start=start_date, end=end_date, freq='D'):
        if single_date.weekday() >= 5:  # Saturday (5) or Sunday (6)
            ax.axvspan( single_date, single_date + pd.Timedelta(days=1), color='blue', alpha=0.1, lw=0 )

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))

    ax.grid(linestyle='--', alpha=0.5)
    sns.despine(ax=ax, top=True, right=True)

    ax.set_title(title)
    ax.set_xlabel('Date')
    ax.set_ylabel('Count')
    ax.legend(frameon=False)
    plt.show()


def bar_with_a_line(bar, line, bins, title, xlabel, ylabel1, ylabel2):
    fig, ax = plt.subplots(figsize=(15, 5))

    ax.hist(bar, bins=bins, color=bicolor[0])
    ax.set_xscale("log")

    ax2 = ax.twinx()
    ax2.plot(np.sqrt(bins[:-1] * bins[1:]), line, color=bicolor[1], marker="o", ms=3, lw=1.5)
    ax2.set_ylim(0,100)
    ax2.set_ylabel(ylabel2)

    ax.grid(linestyle='--', alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel1)
    sns.despine(ax=ax, right=False)
    ax.legend(handles=[plt.Line2D([], [], color=bicolor[1], marker="o", ms=3, label=ylabel2)], loc="upper right")

    plt.show()


def rate_comparison_bars(df, title, xlabel, ylabel, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(15, 5))
    (df.div(df.sum(axis=1), axis=0).fillna(0) * 100).plot.barh(stacked=True, ax=ax, color=bicolor, width=0.8)

    ax.grid(axis="x", linestyle='--', alpha=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 100)
    ax.set_yticklabels([f"{r}\n(n={int(n):,})" for r, n in df.sum(axis=1).items()])
    ax.invert_yaxis()
    sns.despine(ax=ax)
    ax.set_title(title)
    if ax is None:
        plt.show()


def bar_with_a_straight_line(df, line, title, xlabel, ylabel, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(15, 5))

    ax.bar(range(len(df)), df.values, color=bicolor[1])
    ax.axhline(line, color=bicolor[0], ls="--", lw=1)

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([f"≤{i.right:,.0f}" for i in df.index], rotation=45, ha="right")

    ax.grid(linestyle='--', alpha=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    sns.despine(ax=ax)
    ax.set_title(title)

    if ax is None:
        plt.show()


def kaplan_meier(df, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(15, 5))

    for (name, g), col in zip(df.groupby("group"), bicolor):
        KaplanMeierFitter().fit(g["duration"], g["event"], label=name).plot_survival_function(ax=ax, color=col)

    sns.despine(ax=ax)
    ax.grid(linestyle='--', alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.show()


def horizontal_barplot(df, y, x, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(15, 5))

    sns.barplot(data=df, y=y, x=x, color=bicolor[1], legend=False, ax=ax)

    sns.despine(ax=ax)
    ax.grid(linestyle='--', alpha=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.show()


def area_line_with_rate(x, y, err, rate, title, xlabel="", ylabel="", ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(15, 5))

    ax.fill_between(x, y - err, y + err, color=bicolor[0], alpha=0.2)
    ax.plot(x, y, color=bicolor[0])
    ax.axhline(rate, ls="--", color=bicolor[1])

    ax.tick_params(labelbottom=False)
    sns.despine(ax=ax)
    ax.grid(linestyle='--', alpha=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if ax is None:
        plt.show()
    

def log_bar(x, n, title, xlabel="", ylabel="", ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(15, 5))

    width = 0.8 * np.median(np.diff(x)) if len(x) > 1 else 0.2
    ax.bar(x, n, width=width, color=bicolor[1])
    ax.set_yscale("log")
    sns.despine(ax=ax)
    ax.grid(linestyle='--', alpha=0.5)
    ax.set_xlim(-0.1, 5.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if ax is None:
        plt.show()


def double_layered_donut(df, title, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(15, 5))

    arr = df.to_numpy(dtype=float)
    total = arr.sum()

    outer_labels = [f"{r}" for r, n in df.sum(axis=1).items()]
    ax.pie(arr.sum(axis=1), radius=1, labels=outer_labels, labeldistance=1.08, colors=bicolor, wedgeprops=dict(width=0.3, edgecolor="w"))

    inner_wedges, _ = ax.pie(arr.flatten(), radius=0.7, colors=palette, wedgeprops=dict(width=0.3, edgecolor="w"))

    legend_labels = [f"{r} · {c}: {100 * v / total:.1f}%"
                     for r, row in zip(df.index, arr)
                     for c, v in zip(df.columns, row)]
    ax.legend(inner_wedges, legend_labels, loc="center left", bbox_to_anchor=(1.05, 0.5), frameon=False)

    ax.set_aspect("equal")
    ax.set_title(title)

    if ax is None:
        plt.show()


"""
import importlib
importlib.reload(pretty)
"""