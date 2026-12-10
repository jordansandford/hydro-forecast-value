"""Recreational releases: the calendar a release can fall on, the periods releases are owed over,
what each still owes when a plan is made, and ψ, the value of a release made now. The plans
themselves are hydro.simulate's.
"""

import numpy as np
import pandas as pd

from hydro.settings import SEASONAL_SMOOTHING_DAYS


def release_schedule(plant, index, days_of_week, flow_cfs, start_h, length_h):
    """Required recreational release flow per hour (cfs; 0 where none): flow_cfs for length_h hours
    from start_h (EST) on the given days of the week (lower-case names) within the plant's season."""
    flow = pd.Series(0.0, index=index)
    if not days_of_week:
        return flow
    first, last = plant["recreation"]["season"]
    month_day = index.strftime("%m-%d")
    in_season = (month_day >= first) & (month_day <= last)
    on = in_season & index.day_name().str.lower().isin(days_of_week) & (index.hour >= start_h) & (index.hour < start_h + length_h)
    flow[on] = flow_cfs
    return flow


def week_start(days):
    """The Monday of each day's week."""
    return days - pd.to_timedelta(days.dayofweek, "D")


def period_start(plant, days, weeks):
    """The Monday that starts each day's period: periods of `weeks` weeks, counted in each year from
    the week the plant's release season starts in; 0 weeks is the whole season as one period."""
    first = week_start(pd.to_datetime(days.year.astype(str) + "-" + plant["recreation"]["season"][0]))
    if not weeks:
        return first
    return first + pd.to_timedelta(7 * weeks * ((week_start(days) - first).days // (7 * weeks)), "D")


def period_quotas(plant, release_days, periods, pick, weeks):
    """Releases each period owes, by its period_start: `pick` for a whole one, which holds `weeks`
    weeks of the release days' days of the week, or a whole season of them where weeks is 0. A
    period that the run or an end of the season cuts short owes its share, rounded up. Where pick
    is None every release day has a release."""
    in_period = pd.Series(1, index=periods).groupby(level=0).sum()
    if pick is None:
        return in_period
    on = set(release_days.dayofweek)
    whole = weeks * len(on)
    if not weeks:
        first, last = plant["recreation"]["season"]
        whole = pd.Series({start: sum(day.dayofweek in on for day in pd.date_range(f"{start.year}-{first}", f"{start.year}-{last}"))
                           for start in in_period.index})
    return np.minimum(-(-pick * in_period // whole), in_period).astype(int)


def owed_releases(days, release_days, periods, quotas, announced, delivered):
    """What a window's periods still owe, for a plan over `days`.

    release_days are all the days a release can fall on, periods the period_start of each and
    quotas the period_quotas; announced maps the days already decided to their z_d, and delivered
    holds those whose release met its flow in every hour. A period owes N_p: its quota less
    those delivered, and no more than the days it has left can hold. An open day the count leaves
    no choice over is announced for this plan.

    Outputs: (z_d by day of the window, for its release days not open; (days of the window, N_p,
             M_p) for each period with a choice left, M_p being its release days after the window)
    """
    in_window = [i for i, day in enumerate(days) if day in release_days]
    z = {i: announced[days[i]] for i in in_window if days[i] in announced}
    owed = []
    for start in sorted({periods[release_days.get_loc(days[i])] for i in in_window}):
        period = release_days[periods == start]
        here = [i for i in in_window if days[i] in period]
        still_open = [i for i in here if i not in z]
        held = sum(z[i] for i in here if i in z)
        after = int((period > days[-1]).sum())
        n = min(quotas[start] - sum(day in delivered for day in period), held + len(still_open) + after)
        if not still_open:
            continue
        if n - after - held >= len(still_open):
            z.update(dict.fromkeys(still_open, 1))
        elif n <= held:
            z.update(dict.fromkeys(still_open, 0))
        else:
            owed.append((here, n, after))
    return z, owed


def release_value(costs, first, last, share, rule):
    """ψ ($ per release) for a period that owes releases past the window.

    It comes from `costs`, the cost of a release on each release day: those of the other years
    that fall between the days of the year of `first` and `last`, or within
    SEASONAL_SMOOTHING_DAYS of them. With rule "ratio" it is the cost below which `share` of them
    fall, where `share` is the releases still to place over the days left to hold them, so a
    release is made where it costs less than the dearest one it would otherwise need. With "mean"
    it is their mean.
    """
    near = pd.Timedelta(days=SEASONAL_SMOOTHING_DAYS)
    month_day = costs.index.strftime("%m-%d")
    past = costs[(costs.index.year != first.year) & (month_day >= f"{first - near:%m-%d}") & (month_day <= f"{last + near:%m-%d}")]
    if not len(past):
        raise ValueError(f"no release in another year between {first:%m-%d} and {last:%m-%d} to value one by")
    return past.mean() if rule == "mean" else float(np.quantile(past, min(share, 1.0)))


def release_values(days, release_days, periods, announced, owed, costs, rule):
    """ψ by day of the window, for the open days of each of owed_releases' periods that runs past
    the window: release_value of what the period has still to place over the days left to hold it.
    With rule "mean" it is the mean cost over the whole period."""
    psi = {}
    for here, n, after in owed:
        if after:
            still_open = [i for i in here if i not in announced]
            period = release_days[periods == periods[release_days.get_loc(days[here[0]])]]
            first = period[0] if rule == "mean" else days[still_open[0]]
            share = (n - sum(announced.get(i, 0) for i in here)) / (len(still_open) + after)
            psi.update(dict.fromkeys(still_open, release_value(costs, first, period[-1], share, rule)))
    return psi
