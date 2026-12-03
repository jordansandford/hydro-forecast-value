"""Build the hourly input table and run sense checks on the inflow decomposition.

The inflow scale is set by drainage area, so the scale that would balance volumes against observed
outflow is an independent check on it. The observed hourly change in outflow backs the ramp limit.
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from hydro.inputs import build_inputs, forecast_columns, load_gauge, seasonal_inflow, storm_days, water_year
from hydro.plant import load_plant
from hydro.settings import BASE, RESULTS

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"

SEASON = range(6, 11)                 # Jun-Oct, for the summer forecast-share statistic
MELT_MONTHS = (3, 4, 5)               # left out of the storm statistic: melt keeps every component high
ALIGN_LAGS_H = range(0, 25)           # shifts tried when lining up a gauge with the one it is taken out of

# Storm screen: candidate storm weeks in the forecast part of inflow
STORM_MONTHS = range(5, 12)           # May-Nov (avoids ice and most snowmelt)
PRE_D, PERIOD_D, WINDOW_D = 1, 7, 7   # period starts PRE_D days before the storm peak
SPACING_D = 10                        # keep candidates at least this many days apart


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--start", default=BASE["start"])
    ap.add_argument("--end", default=BASE["end"])
    args = ap.parse_args()
    plant = load_plant(args.config)
    RESULTS.mkdir(exist_ok=True)

    inputs = build_inputs(plant, args.start, args.end)
    forecast_cols = forecast_columns(plant)
    inputs["forecastable"] = inputs[forecast_cols].sum(axis=1)
    summarize(inputs, forecast_cols)
    report_known_in_storms(plant, inputs)
    taken_out = {name for c in plant["inflow"]["components"] for name in c.get("less", [])}
    report_taken_out(plant, inputs, args.start, args.end)
    for c in plant["inflow"]["components"]:
        if c["forecast"] and c["name"] not in taken_out:  # a component taken out of another does not move the total
            print(f"\tscale of {c['name']}: {fitted_scale(inputs, plant, c['name']):.4f} balances volumes, config {c['scale']}")
            print("\t  by water year: " + ", ".join(f"{year} {fitted_scale(g, plant, c['name']):.2f}"
                                                    for year, g in inputs.groupby(water_year(inputs.index))))

    daily = check_balance(inputs, plant)
    daily.to_csv(RESULTS / "data_check_daily_balance.csv")
    report_balance(daily, plant)

    ramp = inputs["outflow_obs"].diff().abs()
    print(f"\tobserved hourly change in outflow (cfs/h): p95 {ramp.quantile(0.95):,.0f}, "
          f"p99 {ramp.quantile(0.99):,.0f}, max {ramp.max():,.0f}; config ramp {plant['model']['f_ramp']:,.0f}")

    candidates = storm_candidates(inputs, plant)
    candidates.to_csv(RESULTS / "data_check_storm_candidates.csv", index=False)
    print("\tstorm candidates (top 12, by rise in the forecast part of inflow):")
    print(candidates.head(12).to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    plot(daily, plant)
    print("\twrote results/data_check.png")


def summarize(inputs, forecast_cols):
    print(f"\tperiod {inputs.index.min()} -> {inputs.index.max()} ({len(inputs):,} h)")
    print("\tmissing (% of hours): " + ", ".join(f"{c} {inputs[c].isna().mean():.1%}"
                                             for c in inputs.columns if c not in ("approved", "forecastable")))
    print(f"\tapproved hours: {inputs['approved'].mean():.1%}")
    ok = inputs["inflow"].notna()
    share = inputs.loc[ok, "forecastable"].mean() / inputs.loc[ok, "inflow"].mean()
    summer = ok & inputs.index.month.isin(SEASON)
    share_s = inputs.loc[summer, "forecastable"].mean() / inputs.loc[summer, "inflow"].mean()
    print(f"\tforecast share of inflow ({'+'.join(forecast_cols)}): all {share:.1%}, Jun-Oct {share_s:.1%}")
    print("\thours without data by water year:")
    for year, g in inputs.groupby(water_year(inputs.index)):
        gap = g["inflow"].isna()
        longest = gap.groupby((~gap).cumsum()).sum().max()
        print(f"\t  {year}: inflow {gap.sum():,} (longest gap {longest:,} h), price {g['lmp_da'].isna().sum():,}")


def report_known_in_storms(plant, inputs):
    """How much of a storm arrives through the components a plan takes as known: their flow in
    storm windows beside other days, their share of the water above the seasonal mean in storm
    windows, and how closely their daily departures from that mean follow the forecast components'."""
    names = [c["name"] for c in plant["inflow"]["components"]]
    known = [n for n in names if n not in forecast_columns(plant)]
    daily = inputs[names].resample("D").mean()
    above = daily - seasonal_inflow(plant, daily.index)
    rest = ~daily.index.month.isin(MELT_MONTHS)
    storm = storm_days(plant, inputs).reindex(daily.index, fill_value=False) & rest
    surplus = above[storm].clip(lower=0).sum()
    follows = above[known].sum(axis=1).corr(above[forecast_columns(plant)].sum(axis=1))
    print(f"\tknown components ({'+'.join(known)}) outside March-May: {daily.loc[storm, known].sum(axis=1).mean():,.0f} cfs in storm "
          f"windows, {daily.loc[rest & ~storm, known].sum(axis=1).mean():,.0f} on other days")
    print(f"\t  they hold {surplus[known].sum() / surplus.sum():.0%} of the water above the seasonal mean in those storm windows; "
          f"their daily departure from it follows the forecast components' (r {follows:.2f})")


def report_taken_out(plant, inputs, start, end):
    """For each component taken out of another: the shift at which the two gauges line up best on its
    high-flow hours, beside the config's, and how often what is left of the other falls below zero."""
    by_name = {c["name"]: c for c in plant["inflow"]["components"]}
    for parent in plant["inflow"]["components"]:
        for name in parent.get("less", []):
            c = by_name[name]
            whole, part = load_gauge(parent["site"], start, end)["cfs"], load_gauge(c["site"], start, end)["cfs"]
            high = part > part.quantile(0.9)
            corr = {h: whole[high.shift(h, fill_value=False)].corr(part.shift(h)[high.shift(h, fill_value=False)])
                    for h in ALIGN_LAGS_H}
            best = max(corr, key=corr.get)
            used = c["lag_h"] - parent["lag_h"]
            left = inputs[parent["name"]].dropna()
            print(f"\t{name} taken out of {parent['name']}: gauges line up best {best} h apart (r {corr[best]:.3f}); "
                  f"config {used} h (r {corr[used]:.3f})")
            print(f"\t  {parent['name']} after it: below zero in {(left < 0).mean():.2%} of hours, lowest {left.min():,.0f} cfs; "
                  f"{name} is {inputs[name].mean() / (inputs[name].mean() + left.mean()):.0%} of the gauge's mean flow")


def fitted_scale(inputs, plant, name):
    """Scale of one inflow component that makes mean inflow equal mean observed outflow, with the
    other components as configured, over the hours where every series is present."""
    scale = next(c["scale"] for c in plant["inflow"]["components"] if c["name"] == name)
    others = [c["name"] for c in plant["inflow"]["components"] if c["name"] != name]
    ok = inputs[[name, *others, "outflow_obs"]].notna().all(axis=1)
    unexplained = inputs.loc[ok, "outflow_obs"] - inputs.loc[ok, others].sum(axis=1)
    return scale * unexplained.mean() / inputs.loc[ok, name].mean()


def report_balance(daily, plant):
    r = daily["resid"]
    cap = plant["model"]["v_max"] / 24
    print(f"\tdaily residual (inflow - outflow, cfs): signed mean {r.mean():,.0f}; "
          f"|r| median {r.abs().median():,.0f}, p90 {r.abs().quantile(0.9):,.0f}; band = {cap:,.0f} cfs over a day")
    print(f"\tdays within band: {daily['within_band'].mean():.1%} of {len(daily):,} complete days")
    m = r.groupby(r.index.month).mean()
    print("\tmonthly mean residual (cfs): " + ", ".join(f"{i}:{v:,.0f}" for i, v in m.items()))


def storm_candidates(inputs, plant):
    """Rank storms by the absolute rise in the forecast part of inflow, with clean data.

    For each candidate peak day: rise = daily max of the forecast part − its lowest daily mean
    over the 3 days before. The period runs from PRE_D days before the peak for PERIOD_D days;
    it needs approved, complete data through the end of the last look-ahead window.
    hours_over_cap counts hours with total inflow above turbine capacity (the plant then runs
    flat out under any forecast, so those hours carry little forecast value).
    """
    forecastable = inputs["forecastable"]
    peak = forecastable.resample("D").max()
    base = forecastable.resample("D").mean().shift(1).rolling(3).min()
    rows = []
    for day in peak.index:
        if day.month not in STORM_MONTHS or pd.isna(base[day]):
            continue
        start = day - pd.Timedelta(days=PRE_D)
        per = inputs.loc[start: start + pd.Timedelta(days=PERIOD_D, hours=-1)]
        span = inputs.loc[start: start + pd.Timedelta(days=PERIOD_D + WINDOW_D, hours=-1)]
        if len(span) < 24 * (PERIOD_D + WINDOW_D) or span[["lmp_da", "inflow"]].isna().any().any() \
                or not span["approved"].all():
            continue
        rows.append({"storm": day.date(), "peak_forecastable": peak[day], "rise": peak[day] - base[day],
                     "peak_inflow": per["inflow"].max(),
                     "hours_over_cap": int((per["inflow"] > plant["model"]["q_max"]).sum()),
                     "lmp_mean": per["lmp_da"].mean(), "lmp_max": per["lmp_da"].max()})
    ranked = pd.DataFrame(rows).sort_values("rise", ascending=False)
    keep, taken = [], []  # drop candidates overlapping a bigger one
    for _, row in ranked.iterrows():
        d = pd.Timestamp(row["storm"])
        if all(abs((d - t).days) >= SPACING_D for t in taken):
            keep.append(row)
            taken.append(d)
    return pd.DataFrame(keep)


def plot(daily, plant):
    cap = plant["model"]["v_max"] / 24
    daily = daily.asfreq("D")  # gaps show as breaks, not straight lines
    fig, ax = plt.subplots(3, 1, figsize=(10, 9))

    ax[0].plot(daily.index, daily["inflow"], color=BLUE, lw=1.2, label="Inflow (sum of components)")
    ax[0].plot(daily.index, daily["outflow_obs"], color=ORANGE, lw=1.2, label="Observed outflow (validation gauges)")
    ax[0].set(title=f"Daily mean flow at {plant['name'].title()}", ylabel="cfs")
    ax[0].legend(frameon=False)

    ax[1].plot(daily.index, daily["resid"] / cap, color=BLUE, lw=0.8)
    for y in (-1, 1):
        ax[1].axhline(y, color=GRAY, lw=1, ls="--")
    ax[1].axhline(0, color=GRAY, lw=0.8)
    ax[1].set(title="Daily residual as a fraction of the storage band (dashed = full band)",
              ylabel="(inflow − outflow) × 24 h / band")

    m = daily["resid"].groupby(daily.index.month).mean()
    ax[2].bar(m.index, m.values, color=BLUE, width=0.7)
    ax[2].axhline(0, color=GRAY, lw=0.8)
    for y in (-cap, cap):
        ax[2].axhline(y, color=GRAY, lw=1, ls="--")
    ax[2].set(title="Mean daily residual by month (dashed = full band in one day)", ylabel="cfs",
              xticks=range(1, 13), xlabel="Month")

    for a in ax:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "data_check.png", dpi=150)


def check_balance(inputs, plant):
    """Daily water balance of the inflow decomposition against observed outflow.

    If the inflow is right, daily mean (inflow − outflow) is the pond's storage change
    divided by 24 h. It should be small and fit within the storage band.

    Outputs: DataFrame per complete day with inflow, outflow_obs, resid (cfs, daily mean),
             within_band (|resid| × 24 h ≤ band volume), and approved (all hours approved).
    """
    cols = inputs[["inflow", "outflow_obs"]]
    complete = cols.notna().all(axis=1).resample("D").sum() == 24
    daily = cols.resample("D").mean()[complete]
    daily["resid"] = daily["inflow"] - daily["outflow_obs"]
    daily["within_band"] = daily["resid"].abs() * 24 <= plant["model"]["v_max"]
    daily["approved"] = inputs["approved"].resample("D").min().astype(bool)[complete]
    return daily


if __name__ == "__main__":
    main()
