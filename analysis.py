"""Metrics and merges for WorldMark dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd


def nights_from_stay(check_in: pd.Series, check_out: pd.Series) -> pd.Series:
    ci = pd.to_datetime(check_in, errors="coerce")
    co = pd.to_datetime(check_out, errors="coerce")
    return (co - ci).dt.days.clip(lower=0)


def to_numeric_money(series: pd.Series) -> pd.Series:
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        cleaned = (
            series.astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        cleaned = cleaned.replace({"nan": pd.NA, "None": pd.NA, "": pd.NA})
        return pd.to_numeric(cleaned, errors="coerce")
    return pd.to_numeric(series, errors="coerce")


def resort_norm_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .replace({"nan": pd.NA, "none": pd.NA, "": pd.NA})
    )


def enrich_reservations_for_pricing(df: pd.DataFrame) -> pd.DataFrame:
    """Adds _target_payout, optional cost/min rev, _nights_u, _target_per_night, _resort_norm."""
    out = df.copy()
    idx = out.index
    if "target payout" in out.columns:
        out["_target_payout"] = to_numeric_money(out["target payout"])
    else:
        out["_target_payout"] = pd.Series(np.nan, index=idx, dtype="float64")

    out["_min_rev"] = (
        to_numeric_money(out["Min Rev"]) if "Min Rev" in out.columns else np.nan
    )
    out["_cost_basis"] = (
        to_numeric_money(out["cost basis"]) if "cost basis" in out.columns else np.nan
    )
    out["_total_amount"] = (
        to_numeric_money(out["total_amount"]) if "total_amount" in out.columns else np.nan
    )

    nights_col = pd.Series(np.nan, index=idx, dtype="float64")
    if "nights" in out.columns:
        nights_col = to_numeric_money(out["nights"])
    if "checkin" in out.columns and "checkout" in out.columns:
        calc = nights_from_stay(out["checkin"], out["checkout"]).astype("float64")
        nights_col = nights_col.fillna(calc)
    out["_nights_u"] = nights_col
    out["_target_per_night"] = out["_target_payout"] / out["_nights_u"].replace(0, np.nan)

    if "resort" in out.columns:
        out["_resort_norm"] = resort_norm_series(out["resort"])
    else:
        out["_resort_norm"] = pd.NA

    return out


def merge_reservations_bookings(
    reservations: pd.DataFrame, bookings: pd.DataFrame
) -> pd.DataFrame:
    """Left join reservations to booking rows on normalized confirmation code."""
    b = bookings.copy()
    r = reservations.copy()
    merged = r.merge(
        b,
        on="_conf_norm",
        how="left",
        suffixes=("_res", "_guest"),
        indicator=True,
    )
    return merged


def add_booking_nights(bookings: pd.DataFrame) -> pd.DataFrame:
    out = bookings.copy()
    if "Check-in" in out.columns and "Check-out" in out.columns:
        out["_stay_nights"] = nights_from_stay(out["Check-in"], out["Check-out"])
    else:
        out["_stay_nights"] = pd.Series(np.nan, index=out.index, dtype="float64")
    return out


def _quant25(s: pd.Series) -> float:
    return float(s.quantile(0.25)) if len(s.dropna()) else np.nan


def _quant75(s: pd.Series) -> float:
    return float(s.quantile(0.75)) if len(s.dropna()) else np.nan


def _with_payout_guests_nights(b: pd.DataFrame) -> pd.DataFrame:
    out = add_booking_nights(b.copy())
    if "Total Payout" in out.columns:
        out["_payout_n"] = to_numeric_money(out["Total Payout"])
    else:
        out["_payout_n"] = np.nan
    if "Guests" in out.columns:
        out["_guests_n"] = pd.to_numeric(out["Guests"], errors="coerce")
    else:
        out["_guests_n"] = np.nan
    out["_ppn"] = out["_payout_n"] / out["_stay_nights"].replace(0, np.nan)
    return out


def _bench_core(b: pd.DataFrame) -> pd.DataFrame:
    need = {"Location", "Total Payout"}
    if not need.issubset(b.columns):
        return pd.DataFrame()
    b = _with_payout_guests_nights(b)
    b["_resort_norm"] = resort_norm_series(b["Location"])
    return (
        b.dropna(subset=["_resort_norm"])
        .groupby("_resort_norm", dropna=False)
        .agg(
            guest_bookings=("Confirmation code", "count"),
            median_guest_payout=("_payout_n", "median"),
            mean_guest_payout=("_payout_n", "mean"),
            median_guest_per_night=("_ppn", "median"),
            mean_guest_per_night=("_ppn", "mean"),
            p25_guest_per_night=("_ppn", _quant25),
            p75_guest_per_night=("_ppn", _quant75),
        )
        .reset_index()
    )


def guest_payout_benchmarks(bookings: pd.DataFrame) -> pd.DataFrame:
    """Median/mean payout and per-night rates by resort (all guest rows)."""
    return _bench_core(bookings)


def benchmarks_upcoming_vs_completed(bookings: pd.DataFrame) -> pd.DataFrame:
    """One row per resort: guest $/night split by Upcoming vs Completed."""
    if "_booking_bucket" not in bookings.columns:
        return pd.DataFrame()
    base = pd.DataFrame()
    for bucket, label in [("Upcoming", "upcoming"), ("Completed", "completed")]:
        sub = bookings[bookings["_booking_bucket"] == bucket]
        b = _bench_core(sub)
        if b.empty:
            continue
        b = b.rename(
            columns={
                "median_guest_per_night": f"median_ppn_{label}",
                "mean_guest_per_night": f"mean_ppn_{label}",
                "median_guest_payout": f"median_payout_{label}",
                "guest_bookings": f"bookings_{label}",
                "p25_guest_per_night": f"p25_ppn_{label}",
                "p75_guest_per_night": f"p75_ppn_{label}",
            }
        )
        keep = ["_resort_norm"] + [
            c for c in b.columns if c.endswith(f"_{label}") or c.startswith("bookings_")
        ]
        b = b[[c for c in keep if c in b.columns]]
        base = b if base.empty else base.merge(b, on="_resort_norm", how="outer")
    return base


def resort_season_checkin_stats(bookings: pd.DataFrame) -> pd.DataFrame:
    """Bookings and payout by resort × calendar quarter of check-in (travel season)."""
    df = add_booking_nights(bookings.copy())
    need = {"Location", "Check-in", "Total Payout"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    df["Check-in"] = pd.to_datetime(df["Check-in"], errors="coerce")
    df = df.dropna(subset=["Location", "Check-in"])
    df["_cq"] = df["Check-in"].dt.to_period("Q").astype(str)
    g = df.groupby(["Location", "_cq"], dropna=False).agg(
        bookings=("Confirmation code", "count"),
        total_payout=("Total Payout", "sum"),
        median_payout=("Total Payout", "median"),
        median_nights=("_stay_nights", "median"),
    )
    return g.reset_index()


def resort_checkin_month_stats(bookings: pd.DataFrame) -> pd.DataFrame:
    """Volume by resort × month of check-in."""
    df = add_booking_nights(bookings.copy())
    need = {"Location", "Check-in", "Total Payout"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    df["Check-in"] = pd.to_datetime(df["Check-in"], errors="coerce")
    df = df.dropna(subset=["Location", "Check-in"])
    df["_ym"] = df["Check-in"].dt.to_period("M").astype(str)
    g = df.groupby(["Location", "_ym"], dropna=False).agg(
        bookings=("Confirmation code", "count"),
        total_payout=("Total Payout", "sum"),
        median_payout=("Total Payout", "median"),
    )
    return g.reset_index()


def resort_unit_payout_stats(bookings: pd.DataFrame) -> pd.DataFrame:
    """Bookings and payout by Location × Unit type."""
    df = _with_payout_guests_nights(bookings)
    need = {"Location", "Unit type"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    df["_unit_key"] = df["Unit type"].fillna("(Unknown)").astype(str).str.strip()
    df["_unit_key"] = df["_unit_key"].replace({"": "(Unknown)"})
    g = (
        df.dropna(subset=["Location"])
        .groupby(["Location", "_unit_key"], dropna=False)
        .agg(
            bookings=("Confirmation code", "count"),
            total_payout=("_payout_n", "sum"),
            median_payout=("_payout_n", "median"),
            mean_payout=("_payout_n", "mean"),
        )
        .reset_index()
        .rename(columns={"_unit_key": "Unit type"})
        .sort_values("total_payout", ascending=False)
    )
    return g


def inventory_resort_norms(reservations: pd.DataFrame) -> set[str]:
    """Normalized resort names from inventory (all rows)."""
    if "resort" not in reservations.columns:
        return set()
    return set(resort_norm_series(reservations["resort"]).dropna().astype(str).unique())


def historical_completed_by_resort(completed: pd.DataFrame) -> pd.DataFrame:
    """Completed stays only: payout, guests, nights by resort."""
    df = _with_payout_guests_nights(completed)
    if "Location" not in df.columns:
        return pd.DataFrame()
    df = df.dropna(subset=["Location"])
    return (
        df.groupby("Location", dropna=False)
        .agg(
            stays=("Confirmation code", "count"),
            total_payout=("_payout_n", "sum"),
            median_payout=("_payout_n", "median"),
            mean_payout=("_payout_n", "mean"),
            total_guests=("_guests_n", "sum"),
            mean_guests=("_guests_n", "mean"),
            total_nights=("_stay_nights", "sum"),
            mean_nights=("_stay_nights", "mean"),
            median_nights=("_stay_nights", "median"),
        )
        .reset_index()
        .sort_values("total_payout", ascending=False, na_position="last")
    )


def historical_completed_by_resort_unit(completed: pd.DataFrame) -> pd.DataFrame:
    """Completed: Location × unit — payout, guests, nights."""
    df = _with_payout_guests_nights(completed)
    need = {"Location"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    df["_unit_key"] = df["Unit type"].fillna("(Unknown)").astype(str).str.strip()
    df["_unit_key"] = df["_unit_key"].replace({"": "(Unknown)"})
    df = df.dropna(subset=["Location"])
    return (
        df.groupby(["Location", "_unit_key"], dropna=False)
        .agg(
            stays=("Confirmation code", "count"),
            total_payout=("_payout_n", "sum"),
            median_payout=("_payout_n", "median"),
            mean_payout=("_payout_n", "mean"),
            total_guests=("_guests_n", "sum"),
            mean_guests=("_guests_n", "mean"),
            total_nights=("_stay_nights", "sum"),
            mean_nights=("_stay_nights", "mean"),
        )
        .reset_index()
        .rename(columns={"_unit_key": "Unit type"})
        .sort_values("total_payout", ascending=False, na_position="last")
    )


def historical_completed_by_checkin_month(completed: pd.DataFrame) -> pd.DataFrame:
    """Completed: resort × calendar month of travel check-in (YYYY-MM)."""
    df = _with_payout_guests_nights(completed)
    need = {"Location", "Check-in"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    df["Check-in"] = pd.to_datetime(df["Check-in"], errors="coerce")
    df = df.dropna(subset=["Location", "Check-in"])
    df["_ci_ym"] = df["Check-in"].dt.to_period("M").astype(str)
    return (
        df.groupby(["Location", "_ci_ym"], dropna=False)
        .agg(
            stays=("Confirmation code", "count"),
            total_payout=("_payout_n", "sum"),
            median_payout=("_payout_n", "median"),
            total_guests=("_guests_n", "sum"),
            total_nights=("_stay_nights", "sum"),
        )
        .reset_index()
        .rename(columns={"_ci_ym": "Check-in month"})
        .sort_values(["Location", "Check-in month"])
    )


def historical_completed_by_booked_month(completed: pd.DataFrame) -> pd.DataFrame:
    """Completed: resort × month booking was recorded (**Booked on**)."""
    df = _with_payout_guests_nights(completed)
    need = {"Location", "Booked on"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    df["Booked on"] = pd.to_datetime(df["Booked on"], errors="coerce")
    df = df.dropna(subset=["Location", "Booked on"])
    df["_bo_ym"] = df["Booked on"].dt.to_period("M").astype(str)
    return (
        df.groupby(["Location", "_bo_ym"], dropna=False)
        .agg(
            stays=("Confirmation code", "count"),
            total_payout=("_payout_n", "sum"),
            median_payout=("_payout_n", "median"),
            total_guests=("_guests_n", "sum"),
            total_nights=("_stay_nights", "sum"),
        )
        .reset_index()
        .rename(columns={"_bo_ym": "Booked month"})
        .sort_values(["Location", "Booked month"])
    )


def _agg_bucket_resort_unit(df: pd.DataFrame) -> pd.DataFrame:
    b = _with_payout_guests_nights(df)
    if "Location" not in b.columns:
        return pd.DataFrame()
    b["_unit_key"] = b["Unit type"].fillna("(Unknown)").astype(str).str.strip()
    b["_unit_key"] = b["_unit_key"].replace({"": "(Unknown)"})
    b = b.dropna(subset=["Location"])
    return (
        b.groupby(["Location", "_unit_key"], dropna=False)
        .agg(
            stays=("Confirmation code", "count"),
            median_payout=("_payout_n", "median"),
            mean_payout=("_payout_n", "mean"),
            mean_guests=("_guests_n", "mean"),
            mean_nights=("_stay_nights", "mean"),
            median_nights=("_stay_nights", "median"),
        )
        .reset_index()
        .rename(columns={"_unit_key": "Unit type"})
    )


def compare_upcoming_vs_completed_resort_unit(
    upcoming: pd.DataFrame, completed: pd.DataFrame
) -> pd.DataFrame:
    """Side-by-side median/mean payout, guests, nights: upcoming vs completed by resort × unit."""
    u = _agg_bucket_resort_unit(upcoming)
    c = _agg_bucket_resort_unit(completed)
    if u.empty and c.empty:
        return pd.DataFrame()
    u = u.rename(
        columns={
            "stays": "upcoming_stays",
            "median_payout": "upcoming_median_payout",
            "mean_payout": "upcoming_mean_payout",
            "mean_guests": "upcoming_mean_guests",
            "mean_nights": "upcoming_mean_nights",
            "median_nights": "upcoming_median_nights",
        }
    )
    c = c.rename(
        columns={
            "stays": "completed_stays",
            "median_payout": "completed_median_payout",
            "mean_payout": "completed_mean_payout",
            "mean_guests": "completed_mean_guests",
            "mean_nights": "completed_mean_nights",
            "median_nights": "completed_median_nights",
        }
    )
    m = c.merge(u, on=["Location", "Unit type"], how="outer")
    for col in [
        "upcoming_median_payout",
        "completed_median_payout",
        "upcoming_mean_guests",
        "completed_mean_guests",
        "upcoming_mean_nights",
        "completed_mean_nights",
    ]:
        if col not in m.columns:
            m[col] = np.nan
    m["delta_median_payout"] = m["upcoming_median_payout"] - m["completed_median_payout"]
    m["delta_mean_guests"] = m["upcoming_mean_guests"] - m["completed_mean_guests"]
    m["delta_mean_nights"] = m["upcoming_mean_nights"] - m["completed_mean_nights"]
    return m.sort_values(
        ["upcoming_stays", "completed_stays"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)


def compare_upcoming_vs_completed_by_travel_month(
    upcoming: pd.DataFrame, completed: pd.DataFrame
) -> pd.DataFrame:
    """Same **calendar month of check-in** (Jan–Dec): compare typical upcoming vs completed payout by resort × unit."""
    uc = _with_payout_guests_nights(upcoming)
    cc = _with_payout_guests_nights(completed)
    need = {"Location", "Check-in"}
    if not need.issubset(uc.columns) or not need.issubset(cc.columns):
        return pd.DataFrame()
    uc["Check-in"] = pd.to_datetime(uc["Check-in"], errors="coerce")
    cc["Check-in"] = pd.to_datetime(cc["Check-in"], errors="coerce")
    uc = uc.dropna(subset=["Location", "Check-in"])
    cc = cc.dropna(subset=["Location", "Check-in"])
    uc["_ci_m"] = uc["Check-in"].dt.month
    cc["_ci_m"] = cc["Check-in"].dt.month
    uc["_unit_key"] = uc["Unit type"].fillna("(Unknown)").astype(str).str.strip()
    cc["_unit_key"] = cc["Unit type"].fillna("(Unknown)").astype(str).str.strip()
    u_g = (
        uc.groupby(["Location", "_unit_key", "_ci_m"], dropna=False)
        .agg(
            upcoming_stays=("Confirmation code", "count"),
            upcoming_median_payout=("_payout_n", "median"),
            upcoming_mean_guests=("_guests_n", "mean"),
            upcoming_mean_nights=("_stay_nights", "mean"),
        )
        .reset_index()
    )
    c_g = (
        cc.groupby(["Location", "_unit_key", "_ci_m"], dropna=False)
        .agg(
            completed_stays=("Confirmation code", "count"),
            completed_median_payout=("_payout_n", "median"),
            completed_mean_guests=("_guests_n", "mean"),
            completed_mean_nights=("_stay_nights", "mean"),
        )
        .reset_index()
    )
    m = u_g.merge(c_g, on=["Location", "_unit_key", "_ci_m"], how="outer")
    m = m.rename(columns={"_unit_key": "Unit type", "_ci_m": "Travel month (1–12)"})
    month_names = {
        1: "Jan",
        2: "Feb",
        3: "Mar",
        4: "Apr",
        5: "May",
        6: "Jun",
        7: "Jul",
        8: "Aug",
        9: "Sep",
        10: "Oct",
        11: "Nov",
        12: "Dec",
    }
    m["Travel month name"] = m["Travel month (1–12)"].map(month_names)
    m["delta_median_payout"] = m["upcoming_median_payout"] - m["completed_median_payout"]
    m["delta_mean_guests"] = m["upcoming_mean_guests"] - m["completed_mean_guests"]
    m["delta_mean_nights"] = m["upcoming_mean_nights"] - m["completed_mean_nights"]
    return m.sort_values(
        ["Location", "Travel month (1–12)", "Unit type"],
        na_position="last",
    ).reset_index(drop=True)


def completed_pricing_hints_inventory_resorts(
    completed: pd.DataFrame,
    reservations: pd.DataFrame,
    min_stays_month: int = 2,
    min_stays_day: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    For resorts present on inventory only: (1) month-of-travel stats, (2) hot check-in day ranges
    within each month, (3) one-line suggestion strings per resort×unit×month.
    """
    inv = inventory_resort_norms(reservations)
    if not inv:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df = _with_payout_guests_nights(completed)
    if "Location" not in df.columns or "Check-in" not in df.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df["Check-in"] = pd.to_datetime(df["Check-in"], errors="coerce")
    df = df.dropna(subset=["Location", "Check-in"])
    df["_loc_norm"] = resort_norm_series(df["Location"])
    df = df[df["_loc_norm"].isin(inv)]
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df["_unit_key"] = df["Unit type"].fillna("(Unknown)").astype(str).str.strip()
    df["_unit_key"] = df["_unit_key"].replace({"": "(Unknown)"})
    df["_ci_month"] = df["Check-in"].dt.month
    df["_ci_day"] = df["Check-in"].dt.day
    df["_ci_month_name"] = df["Check-in"].dt.strftime("%B")

    month_stats = (
        df.groupby(["Location", "_unit_key", "_ci_month", "_ci_month_name"], dropna=False)
        .agg(
            completed_stays=("Confirmation code", "count"),
            avg_total_payout=("_payout_n", "mean"),
            median_total_payout=("_payout_n", "median"),
            avg_per_night=("_ppn", "mean"),
            median_per_night=("_ppn", "median"),
            avg_guests=("_guests_n", "mean"),
            avg_nights=("_stay_nights", "mean"),
        )
        .reset_index()
    )
    month_stats = month_stats[month_stats["completed_stays"] >= min_stays_month]
    month_stats = month_stats.rename(
        columns={"_unit_key": "Unit type", "_ci_month": "Month #", "_ci_month_name": "Month name"}
    )

    by_day = (
        df.groupby(["Location", "_unit_key", "_ci_month", "_ci_day"], dropna=False)
        .agg(
            stays=("Confirmation code", "count"),
            avg_payout=("_payout_n", "mean"),
            median_payout=("_payout_n", "median"),
            avg_ppn=("_ppn", "mean"),
        )
        .reset_index()
    )
    by_day = by_day[by_day["stays"] >= min_stays_day]

    # Per Location × unit × calendar month: top days by avg payout → merge consecutive days into ranges
    peak_records = []
    month_num_to_name = {
        1: "January",
        2: "February",
        3: "March",
        4: "April",
        5: "May",
        6: "June",
        7: "July",
        8: "August",
        9: "September",
        10: "October",
        11: "November",
        12: "December",
    }
    for (loc, unit, mnum), g in by_day.groupby(["Location", "_unit_key", "_ci_month"]):
        if len(g) < 1:
            continue
        g2 = g.sort_values("avg_payout", ascending=False).head(8)
        days_sorted = sorted(g2["_ci_day"].unique().tolist())
        # merge consecutive days into ranges
        ranges: list[tuple[int, int]] = []
        if days_sorted:
            start = prev = days_sorted[0]
            for d in days_sorted[1:]:
                if d == prev + 1:
                    prev = d
                else:
                    ranges.append((start, prev))
                    start = prev = d
            ranges.append((start, prev))
        mn = month_num_to_name.get(int(mnum), str(mnum))
        for a, b in ranges[:4]:
            sub = g[(g["_ci_day"] >= a) & (g["_ci_day"] <= b)]
            w_stays = float(sub["stays"].sum())
            if w_stays <= 0:
                continue
            avg_total = float((sub["avg_payout"] * sub["stays"]).sum() / w_stays)
            avg_ppn_w = float((sub["avg_ppn"] * sub["stays"]).sum() / w_stays)
            peak_records.append(
                {
                    "Location": loc,
                    "Unit type": unit,
                    "Month": mn,
                    "Check-in day range": f"{mn} {a}" + (f"–{b}" if a != b else ""),
                    "days_start": a,
                    "days_end": b,
                    "stays_in_window": int(w_stays),
                    "avg_total_payout_window": avg_total,
                    "avg_per_night_window": avg_ppn_w,
                }
            )

    peaks = pd.DataFrame(peak_records)
    if not peaks.empty:
        peaks = peaks.sort_values(
            ["Location", "Unit type", "avg_total_payout_window"],
            ascending=[True, True, False],
            na_position="last",
        )

    def _money(x) -> str:
        v = float(x) if pd.notna(x) else np.nan
        return f"${v:,.0f}" if pd.notna(v) else "—"

    hints = []
    if not month_stats.empty:
        for _, r in month_stats.iterrows():
            hints.append(
                {
                    "Suggestion": (
                        f"{r['Location']} — {r['Unit type']} in {r['Month name']}: "
                        f"guests paid avg {_money(r['avg_total_payout'])} total "
                        f"(median {_money(r['median_total_payout'])}; ~{_money(r['median_per_night'])}/night median). "
                        f"Based on {int(r['completed_stays'])} completed stay(s)."
                    ),
                    "Location": r["Location"],
                    "Unit type": r["Unit type"],
                    "Month name": r["Month name"],
                }
            )
    if not peaks.empty:
        for _, r in peaks.iterrows():
            hints.append(
                {
                    "Suggestion": (
                        f"{r['Location']} — {r['Unit type']}, peak demand window **{r['Check-in day range']}**: "
                        f"avg total payout about **{_money(r['avg_total_payout_window'])}** "
                        f"(~{_money(r['avg_per_night_window'])}/night), from {int(r['stays_in_window'])} completed check-in(s) "
                        f"on those calendar day(s). Consider pricing unrented inventory in that window toward this band."
                    ),
                    "Location": r["Location"],
                    "Unit type": r["Unit type"],
                    "Month": r["Month"],
                }
            )

    hints_df = pd.DataFrame(hints)
    return month_stats, peaks, hints_df


def resort_top_checkin_dates(
    bookings: pd.DataFrame, min_bookings: int = 2
) -> pd.DataFrame:
    """Most common travel check-in dates per resort with payout."""
    df = bookings.copy()
    need = {"Location", "Check-in", "Total Payout"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    df["Check-in"] = pd.to_datetime(df["Check-in"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["Location", "Check-in"])
    g = df.groupby(["Location", "Check-in"], dropna=False).agg(
        bookings=("Confirmation code", "count"),
        total_payout=("Total Payout", "sum"),
        median_payout=("Total Payout", "median"),
    )
    g = g.reset_index()
    g = g[g["bookings"] >= min_bookings]
    return g.sort_values(["Location", "bookings", "total_payout"], ascending=[True, False, False])


def pricing_by_resort_week(
    bookings: pd.DataFrame,
) -> pd.DataFrame:
    """Median payout per night by resort and ISO week (Booked on)."""
    df = add_booking_nights(bookings)
    need = {"Location", "Booked on", "Total Payout"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    df = df.dropna(subset=["Location", "Booked on"])
    df["Booked on"] = pd.to_datetime(df["Booked on"], errors="coerce")
    df = df[df["Booked on"].notna()]
    df["_week"] = df["Booked on"].dt.to_period("W").astype(str)
    df["_rn"] = df["_stay_nights"].fillna(0).replace(0, np.nan)
    df["_payout_per_night"] = df["Total Payout"] / df["_rn"]
    grp = df.groupby(["Location", "_week"], dropna=False).agg(
        bookings=("Confirmation code", "count"),
        avg_payout=("Total Payout", "mean"),
        median_payout=("Total Payout", "median"),
        avg_payout_per_night=("_payout_per_night", "median"),
    )
    return grp.reset_index()


def merged_rented_financials(merged: pd.DataFrame) -> pd.DataFrame:
    """One row per confirmation code: inventory vs guest payout when matched (rented)."""
    both = merged[merged["_merge"] == "both"].copy()
    if both.empty or "Total Payout" not in both.columns:
        return pd.DataFrame()

    def first_non_na(s: pd.Series):
        x = s.dropna()
        return x.iloc[0] if len(x) else np.nan

    agg_map: dict = {
        "guest_payout_sum": ("Total Payout", "sum"),
        "guest_payout_mean": ("Total Payout", "mean"),
        "guest_rows": ("Total Payout", "count"),
    }
    if "_cost_basis" in both.columns:
        agg_map["cost_basis"] = ("_cost_basis", first_non_na)
    if "_target_payout" in both.columns:
        agg_map["inv_target_payout"] = ("_target_payout", first_non_na)
    if "resort" in both.columns:
        agg_map["resort"] = ("resort", first_non_na)
    if "checkin" in both.columns:
        agg_map["checkin"] = ("checkin", first_non_na)

    return both.groupby("_conf_norm", dropna=False).agg(**agg_map).reset_index()
