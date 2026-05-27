"""
WorldMark reservations + guest bookings dashboard.

Run: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from analysis import (
    add_booking_nights,
    benchmarks_upcoming_vs_completed,
    compare_upcoming_vs_completed_by_travel_month,
    compare_upcoming_vs_completed_resort_unit,
    completed_pricing_hints_inventory_resorts,
    enrich_reservations_for_pricing,
    guest_payout_benchmarks,
    historical_completed_by_booked_month,
    historical_completed_by_checkin_month,
    historical_completed_by_resort,
    historical_completed_by_resort_unit,
    merge_reservations_bookings,
    merged_rented_financials,
    pricing_by_resort_week,
    resort_checkin_month_stats,
    resort_season_checkin_stats,
    resort_top_checkin_dates,
    resort_unit_payout_stats,
)
from data_loader import (
    DEFAULT_GUEST_BOOK,
    DEFAULT_RESERVATIONS,
    combined_bookings,
    load_guest_bookings,
    load_reservations,
    parse_dates,
)

st.set_page_config(
    page_title="WorldMark Pricing & Bookings",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOC = "Location"
PAYOUT = "Total Payout"

def series_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a numeric Series aligned to df.index (never a bare scalar when a column is missing)."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def money_label(x) -> str:
    """Format currency; never calls float() on pandas NA (avoids NAType errors)."""
    try:
        v = pd.to_numeric(x, errors="coerce")
        if pd.isna(v):
            return "—"
        return f"${float(v):,.0f}"
    except (TypeError, ValueError):
        return "—"


def nights_label(x) -> str:
    try:
        v = pd.to_numeric(x, errors="coerce")
        if pd.isna(v):
            return "—"
        return f"{int(round(float(v))):,}"
    except (TypeError, ValueError):
        return "—"


@st.cache_data(show_spinner=False)
def load_all(res_path: str, guest_path: str):
    res = load_reservations(Path(res_path))
    up, co = load_guest_bookings(Path(guest_path))
    date_cols = ["Check-in", "Check-out", "Booked on", "Res Check-In", "Res Check-Out"]
    up = add_booking_nights(parse_dates(up.copy(), date_cols))
    co = add_booking_nights(parse_dates(co.copy(), date_cols))
    all_b = combined_bookings(up, co)
    res = parse_dates(res, ["checkin", "checkout", "booking_date"])
    res = enrich_reservations_for_pricing(res)
    merged = merge_reservations_bookings(res, all_b)
    return res, up, co, all_b, merged


def sidebar_help():
    with st.sidebar:
        st.divider()
        with st.expander("How to read this dashboard", expanded=False):
            st.markdown(
                """
**Files**

1. **Inventory (reservations)** — Resorts, check-in/out, **cost basis**, **target payout**, guest codes.
2. **Guest workbook** — **Upcoming** vs **Completed** sheets combined: **Total Payout**, **Booked on**, travel **Check-in** / **Check-out**, **Location**, **Unit type**.

**Matching**

Confirmation code links inventory ↔ guest rows.

**Suggested unrented pricing**

Uses **completed** guest history only (same resort names as on inventory): **$/night** and total-stay benchmarks so you can compare **target payout** to what guests already paid.

**Check-in analysis**

Groups stays by **travel start date** and **season** (quarter of check-in)—different from **Booked on** (when the booking was recorded).
"""
            )


def main():
    st.title("WorldMark inventory & guest revenue")
    st.markdown(
        "**Summary** = completed guest history + explicit upcoming comparisons. **Unrented** uses completed benchmarks "
        "and inventory-only charge hints. Other tabs may still show **all** guest rows for charts—see captions."
    )

    sidebar_help()

    with st.sidebar:
        st.header("Data files")
        res_default = str(DEFAULT_RESERVATIONS)
        guest_default = str(DEFAULT_GUEST_BOOK)
        res_path = st.text_input("Reservations Excel", value=res_default)
        guest_path = st.text_input("Guest bookings Excel", value=guest_default)
        if st.button("Reload data", type="primary"):
            st.cache_data.clear()
            st.rerun()

    try:
        reservations, upcoming, completed, bookings_all, merged = load_all(
            res_path, guest_path
        )
    except Exception as e:
        st.error(f"Could not load data: {e}")
        return

    st.sidebar.success(
        f"Loaded · Inventory **{len(reservations):,}** · Completed **{len(completed):,}** · "
        f"Upcoming **{len(upcoming):,}** · Guest rows **{len(bookings_all):,}**"
    )

    unrented = reservations[~reservations["_is_rented"]]
    rented = reservations[reservations["_is_rented"]]
    rented_ct = int(len(rented))
    unrented_ct = int(len(unrented))

    benchmarks = guest_payout_benchmarks(completed)
    bench_split = benchmarks_upcoming_vs_completed(bookings_all)

    hist_resort = historical_completed_by_resort(completed)
    hist_resort_unit = historical_completed_by_resort_unit(completed)
    hist_ci_month = historical_completed_by_checkin_month(completed)
    hist_bo_month = historical_completed_by_booked_month(completed)
    cmp_resort_unit = compare_upcoming_vs_completed_resort_unit(upcoming, completed)
    cmp_travel_month = compare_upcoming_vs_completed_by_travel_month(upcoming, completed)
    hint_month, hint_peaks, hint_lines = completed_pricing_hints_inventory_resorts(
        completed, reservations
    )

    tp_un = pd.to_numeric(unrented["_target_payout"], errors="coerce").sum(skipna=True)
    tp_un_n = pd.to_numeric(unrented["_target_payout"], errors="coerce").notna().sum()
    minrev_un = (
        pd.to_numeric(unrented["_min_rev"], errors="coerce").sum(skipna=True)
        if "_min_rev" in unrented.columns
        else pd.NA
    )
    nights_un = pd.to_numeric(unrented["_nights_u"], errors="coerce").sum(skipna=True)
    guest_payout_total = (
        pd.to_numeric(bookings_all[PAYOUT], errors="coerce").sum(skipna=True)
        if PAYOUT in bookings_all.columns
        else pd.NA
    )
    guest_payout_completed = (
        pd.to_numeric(completed[PAYOUT], errors="coerce").sum(skipna=True)
        if PAYOUT in completed.columns
        else pd.NA
    )
    guest_payout_upcoming = (
        pd.to_numeric(upcoming[PAYOUT], errors="coerce").sum(skipna=True)
        if PAYOUT in upcoming.columns
        else pd.NA
    )

    booked = bookings_all.dropna(subset=["Booked on"]).copy()

    # --- Upcoming vs completed aggregates ---
    bucket_stats = pd.DataFrame()
    if "_booking_bucket" in bookings_all.columns and PAYOUT in bookings_all.columns:
        bucket_stats = (
            bookings_all.groupby("_booking_bucket", dropna=False)
            .agg(
                rows=("Confirmation code", "count"),
                total_payout=(PAYOUT, lambda s: pd.to_numeric(s, errors="coerce").sum(skipna=True)),
                median_payout=(PAYOUT, lambda s: pd.to_numeric(s, errors="coerce").median()),
                mean_payout=(PAYOUT, lambda s: pd.to_numeric(s, errors="coerce").mean()),
            )
            .reset_index()
        )

    rented_fin = merged_rented_financials(merged)

    tab_ov, tab_uc, tab_un, tab_res, tab_cal, tab_tr, tab_stay, tab_px, tab_recent = st.tabs(
        [
            "Summary",
            "Upcoming vs completed",
            "Unrented & pricing",
            "Resorts & units",
            "Check-in & seasons",
            "Booking dates",
            "Stay length",
            "Pricing trends",
            "Recent",
        ]
    )

    # ----- Summary -----
    with tab_ov:
        st.subheader("Inventory snapshot")
        st.caption(
            "**Inventory** = reservations file. **Historical guest $** below uses **Completed** rows only "
            "(not mixed with upcoming). Upcoming appears only in the comparison section."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Inventory rows", f"{len(reservations):,}")
        c2.metric("Rented / assigned rows", f"{rented_ct:,}")
        c3.metric("Unrented rows", f"{unrented_ct:,}")
        c4.metric("Guest rows (all sheets)", f"{len(bookings_all):,}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric(
            "Sum target payout (unrented)",
            money_label(tp_un),
            help="Only rows with a numeric target.",
        )
        c6.metric("Unrented rows with target $", f"{int(tp_un_n):,}")
        c7.metric("Sum guest payout (completed only)", money_label(guest_payout_completed))
        c8.metric("Sum nights (unrented inventory)", nights_label(nights_un))

        c9, c10 = st.columns(2)
        c9.metric("Sum guest payout (upcoming only)", money_label(guest_payout_upcoming))
        c10.metric("Sum guest payout (all rows)", money_label(guest_payout_total))

        mv = pd.to_numeric(minrev_un, errors="coerce")
        if pd.notna(mv) and float(mv) != 0:
            st.metric("Sum Min Rev (unrented)", money_label(mv))

        st.subheader("Historical performance — **completed** stays only")
        if hist_resort.empty:
            st.info("No completed guest rows with Location / payout.")
        else:
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Completed stays (rows)", f"{len(completed):,}")
            h2.metric(
                "Total payout (completed)",
                money_label(pd.to_numeric(completed[PAYOUT], errors="coerce").sum(skipna=True)),
            )
            sn = series_numeric(completed, "_stay_nights")
            sg = series_numeric(completed, "Guests")
            h3.metric("Sum stay nights (completed)", nights_label(sn.sum(skipna=True)))
            h4.metric(
                "Sum Guests column (completed)",
                nights_label(sg.sum(skipna=True)) if bool(sg.notna().any()) else "—",
            )

            st.markdown("**By resort** — stays, payout, guests, nights")
            resort_opts = sorted(
                hist_resort["Location"].dropna().unique().tolist(),
                key=lambda x: str(x).strip().lower(),
            )
            fc1, fc2, fc3 = st.columns([2, 1, 1])
            with fc1:
                sum_resort_pick = st.multiselect(
                    "Filter resorts (tables below)",
                    resort_opts,
                    default=[],
                    help="Leave empty to include every resort in the historical tables.",
                    key="sum_hist_resort_filter",
                )
            with fc2:
                sum_hist_rows = st.number_input(
                    "Max rows / table",
                    min_value=10,
                    max_value=500,
                    value=60,
                    step=10,
                    key="sum_hist_max_rows",
                )
            with fc3:
                filt_hist = hist_resort[hist_resort["Location"].isin(sum_resort_pick)] if sum_resort_pick else hist_resort
                st.download_button(
                    label="Download filtered “by resort” CSV",
                    data=filt_hist.to_csv(index=False).encode("utf-8"),
                    file_name="historical_completed_by_resort.csv",
                    mime="text/csv",
                    key="dl_hist_resort",
                )

            nr = int(sum_hist_rows)
            st.dataframe(filt_hist.head(nr), width="stretch", height=min(40 + nr * 24, 520))

            if not hist_resort_unit.empty:
                st.markdown("**By resort × unit type**")
                hu = (
                    hist_resort_unit[hist_resort_unit["Location"].isin(sum_resort_pick)]
                    if sum_resort_pick
                    else hist_resort_unit
                )
                st.dataframe(hu.head(nr), width="stretch", height=min(40 + nr * 22, 520))

            if not hist_ci_month.empty:
                st.markdown("**By travel check-in month (YYYY-MM)** — when the stay started")
                hci = (
                    hist_ci_month[hist_ci_month["Location"].isin(sum_resort_pick)]
                    if sum_resort_pick
                    else hist_ci_month
                )
                st.dataframe(hci.head(nr), width="stretch", height=min(40 + nr * 22, 520))

            if not hist_bo_month.empty:
                st.markdown("**By booking month (Booked on)** — when the reservation was recorded")
                hbo = (
                    hist_bo_month[hist_bo_month["Location"].isin(sum_resort_pick)]
                    if sum_resort_pick
                    else hist_bo_month
                )
                st.dataframe(hbo.head(nr), width="stretch", height=min(40 + nr * 22, 520))

        st.subheader("Upcoming **vs** completed — pricing & stay shape")
        st.caption(
            "Compare what you are charging **now** (upcoming) with **historical completed** medians "
            "for the same resort and unit, and by **calendar month of check-in** (Jan–Dec)."
        )
        cmp_loc: list = []
        if cmp_resort_unit.empty:
            st.info("Need upcoming and completed rows with Location, Unit type, and payout.")
        else:
            st.markdown("**Resort × unit** — median payout, mean guests & nights, deltas (upcoming − completed)**")
            cmp_loc_opts = sorted(
                cmp_resort_unit["Location"].dropna().unique().tolist(),
                key=lambda x: str(x).strip().lower(),
            )
            cmp_loc = st.multiselect(
                "Filter comparison by resort",
                cmp_loc_opts,
                default=[],
                help="Leave empty to show all. Positive delta = upcoming median payout higher than completed.",
                key="sum_cmp_resort",
            )
            cmp_view = (
                cmp_resort_unit[cmp_resort_unit["Location"].isin(cmp_loc)]
                if cmp_loc
                else cmp_resort_unit
            )
            st.dataframe(cmp_view.head(150), width="stretch", height=380)

        if not cmp_travel_month.empty:
            st.markdown("**Same travel month (1–12)** — e.g. all June check-ins: upcoming vs completed**")
            filt = cmp_travel_month["upcoming_stays"].fillna(0) > 0
            show_tm = cmp_travel_month[filt] if filt.any() else cmp_travel_month
            tm_view = show_tm[show_tm["Location"].isin(cmp_loc)] if cmp_loc and "Location" in show_tm.columns else show_tm
            st.dataframe(tm_view.head(150), width="stretch", height=400)

        st.info(
            "Bucket totals and pie chart for upcoming vs completed are on the **Upcoming vs completed** tab "
            "(kept separate from the historical summary above)."
        )

        st.subheader("Charge hints (inventory resorts, from **completed** history)")
        if not hint_lines.empty:
            st.dataframe(hint_lines[["Suggestion"]].head(20), width="stretch", height=280)
        else:
            st.caption("No overlapping resort names between inventory and completed guest Location, or not enough data.")

        st.subheader("Confirmation-code match quality")
        book_codes = set(bookings_all["_conf_norm"].dropna())
        res_codes = reservations["_conf_norm"].dropna()
        matched_unique = int(res_codes.isin(book_codes).sum())
        both = merged[merged["_merge"] == "both"]
        st.write(
            f"- **{matched_unique}** inventory rows share a code that appears on a guest row "
            f"(`both` merge expands to **{len(both):,}** rows when codes repeat)."
        )
        no_guest_match = ~reservations["_conf_norm"].isin(book_codes)
        st.write(
            f"- **{int(no_guest_match.sum())}** inventory rows have **no** matching guest row."
        )

        if not rented_fin.empty:
            st.subheader("Rented stays: guest payout vs inventory (matched codes)")
            st.caption(
                "One row per confirmation code. **Guest payout** summed if duplicate guest rows exist. "
                "**Cost basis** from inventory when present."
            )
            rf_show = rented_fin.copy()
            if "guest_payout_sum" in rf_show.columns and "cost_basis" in rf_show.columns:
                rf_show["_margin_vs_cost"] = (
                    pd.to_numeric(rf_show["guest_payout_sum"], errors="coerce")
                    - pd.to_numeric(rf_show["cost_basis"], errors="coerce")
                )
            st.dataframe(rf_show.head(200), width="stretch", height=280)
            gp = series_numeric(rf_show, "guest_payout_sum")
            cb = series_numeric(rf_show, "cost_basis")
            st.metric("Sum guest payout (matched codes)", money_label(gp.sum(skipna=True)))
            if bool(cb.notna().any()):
                st.metric("Sum cost basis (matched)", money_label(cb.sum(skipna=True)))

    # ----- Upcoming vs completed -----
    with tab_uc:
        st.subheader("Guest bookings: upcoming vs completed")
        st.markdown(
            "Compare **volume**, **Total Payout**, and typical **$/night** between sheets. "
            "**Unrented** benchmarks use **completed** history; this tab is the mix view."
        )
        if bucket_stats.empty:
            st.warning("Need `_booking_bucket` and Total Payout.")
        else:
            st.dataframe(bucket_stats, width="stretch", height=160)
            if len(bucket_stats) >= 2:
                fig_pie_uc = px.pie(
                    bucket_stats,
                    names="_booking_bucket",
                    values="total_payout",
                    title="Share of guest payout $ by bucket",
                )
                st.plotly_chart(fig_pie_uc, width="stretch")

        if LOC in bookings_all.columns and PAYOUT in bookings_all.columns and "_booking_bucket" in bookings_all.columns:
            by_loc_bucket = (
                bookings_all.assign(
                    _payout=pd.to_numeric(bookings_all[PAYOUT], errors="coerce"),
                    _nights=pd.to_numeric(bookings_all["_stay_nights"], errors="coerce"),
                )
                .assign(_ppn=lambda d: d["_payout"] / d["_nights"].replace(0, pd.NA))
                .groupby([LOC, "_booking_bucket"], dropna=False)
                .agg(bookings=("Confirmation code", "count"), payout_sum=("_payout", "sum"), median_ppn=("_ppn", "median"))
                .reset_index()
                .sort_values("payout_sum", ascending=False)
            )
            st.subheader("Top resort × bucket by sum payout")
            st.dataframe(by_loc_bucket.head(60), width="stretch", height=360)

            bc = bookings_all.groupby("_booking_bucket").size().reset_index(name="rows")
            fig_bc = px.bar(bc, x="_booking_bucket", y="rows", title="Row counts by bucket")
            st.plotly_chart(fig_bc, width="stretch")

        if not bench_split.empty:
            st.subheader("Typical guest $/night by resort: upcoming vs completed")
            st.dataframe(bench_split.head(80), width="stretch", height=400)

    # ----- Unrented -----
    with tab_un:
        st.subheader("Unrented inventory & what you can charge")
        st.markdown(
            "**Target payout** = your goal from inventory. **Guest benchmarks** use **completed** stays only "
            "so they are not mixed with upcoming. **Upcoming vs completed** $/night columns still come from the split view."
        )

        u = unrented.copy()
        if not benchmarks.empty and "_resort_norm" in u.columns:
            merge_cols = [
                "_resort_norm",
                "median_guest_per_night",
                "mean_guest_per_night",
                "p25_guest_per_night",
                "p75_guest_per_night",
                "guest_bookings",
            ]
            mc = [c for c in merge_cols if c in benchmarks.columns]
            u = u.merge(benchmarks[mc], on="_resort_norm", how="left")
            u["_gap_vs_median_guest_ppn"] = (
                pd.to_numeric(u["_target_per_night"], errors="coerce")
                - pd.to_numeric(u["median_guest_per_night"], errors="coerce")
            )

        if not bench_split.empty and "_resort_norm" in u.columns:
            sc_cols = ["_resort_norm"] + [
                c
                for c in bench_split.columns
                if c != "_resort_norm" and ("median_ppn" in c or "p25_ppn" in c or "p75_ppn" in c)
            ]
            u = u.merge(
                bench_split[[c for c in sc_cols if c in bench_split.columns]],
                on="_resort_norm",
                how="left",
            )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Unrented rows", f"{unrented_ct:,}")
        r2.metric("Sum target payout", money_label(tp_un))
        avg_tp = pd.to_numeric(unrented["_target_payout"], errors="coerce").mean(skipna=True)
        r3.metric("Avg target / row", money_label(avg_tp))
        med_ppn = pd.to_numeric(unrented["_target_per_night"], errors="coerce").median(skipna=True)
        r4.metric("Median target $/night", money_label(med_ppn))

        if unrented_ct:
            st.caption(
                f"{100.0 * tp_un_n / unrented_ct:.0f}% of unrented rows have a numeric target "
                f"({tp_un_n:,} of {unrented_ct:,})."
            )

        st.info(
            "**Suggested charge for unrented weeks:** compare **target $/night** to "
            "**median guest $/night (completed history)** and to **completed** vs **upcoming** split columns when present. "
            "The **p25–p75 guest $/night** band is from **completed** payouts only."
        )

        if not hint_month.empty or not hint_peaks.empty:
            st.subheader("Inventory-resort charge hints (completed only)")
            st.caption(
                "Only **resorts on your inventory** sheet (name match) and **completed** guest payouts. "
                "Month rows = all check-ins in that calendar month; peak rows = high-paying check-in day-of-month bands."
            )
            if not hint_month.empty:
                st.markdown("**By travel month × unit**")
                st.dataframe(hint_month, width="stretch", height=280)
            if not hint_peaks.empty:
                st.markdown("**Peak check-in day ranges within a month**")
                st.dataframe(
                    hint_peaks.drop(columns=["days_start", "days_end"], errors="ignore"),
                    width="stretch",
                    height=320,
                )
            if not hint_lines.empty:
                st.markdown("**Readable suggestions**")
                st.dataframe(hint_lines[["Suggestion"]], width="stretch", height=400)

        show_compare = [
            c
            for c in [
                "resort",
                "checkin",
                "checkout",
                "_nights_u",
                "_target_payout",
                "_target_per_night",
                "_cost_basis",
                "median_guest_per_night",
                "p25_guest_per_night",
                "p75_guest_per_night",
                "_gap_vs_median_guest_ppn",
                "median_ppn_completed",
                "median_ppn_upcoming",
                "guest_bookings",
            ]
            if c in u.columns
        ]
        if show_compare:
            st.subheader("Unrented rows vs guest benchmarks")
            disp = u[show_compare].rename(
                columns={
                    "_nights_u": "Nights",
                    "_target_payout": "Target payout",
                    "_target_per_night": "Target $/night",
                    "_cost_basis": "Cost basis",
                    "median_guest_per_night": "Median guest $/night (completed)",
                    "p25_guest_per_night": "Guest p25 $/night (completed)",
                    "p75_guest_per_night": "Guest p75 $/night (completed)",
                    "_gap_vs_median_guest_ppn": "Gap vs median guest",
                    "median_ppn_completed": "Median $/night — upcoming vs completed split (completed)",
                    "median_ppn_upcoming": "Median $/night — split (upcoming)",
                }
            )
            sort_col = "Gap vs median guest" if "Gap vs median guest" in disp.columns else None
            st.dataframe(
                disp.sort_values(sort_col, ascending=False, na_position="last")
                if sort_col
                else disp,
                width="stretch",
                height=420,
            )

        if "resort" in unrented.columns and tp_un_n > 0:
            by_res = (
                unrented.dropna(subset=["resort"])
                .groupby("resort", dropna=False)
                .agg(
                    unrented_rows=("resort", "count"),
                    sum_target_payout=("_target_payout", lambda s: pd.to_numeric(s, errors="coerce").sum(skipna=True)),
                    median_target_per_night=("_target_per_night", lambda s: pd.to_numeric(s, errors="coerce").median()),
                    sum_nights=("_nights_u", lambda s: pd.to_numeric(s, errors="coerce").sum(skipna=True)),
                )
                .reset_index()
                .sort_values("sum_target_payout", ascending=False, na_position="last")
            )
            by_res["target_ppn_weighted"] = by_res["sum_target_payout"] / by_res["sum_nights"].replace(0, pd.NA)
            st.subheader("Unrented target $ by resort")
            st.dataframe(by_res.head(40), width="stretch", height=320)

        st.subheader("All unrented rows")
        detail_u = [
            c
            for c in [
                "resort",
                "checkin",
                "checkout",
                "_nights_u",
                "_target_payout",
                "_target_per_night",
                "_min_rev",
                "_cost_basis",
                "guest confirmation code",
                "rented?",
                "confirmation",
            ]
            if c in unrented.columns
        ]
        sort_cols = [c for c in ["checkin", "resort"] if c in unrented.columns]
        st.dataframe(
            unrented[detail_u].sort_values(sort_cols, ascending=True)
            if sort_cols
            else unrented[detail_u],
            width="stretch",
            height=360,
        )

    # ----- Resorts & units -----
    with tab_res:
        if LOC not in bookings_all.columns:
            st.warning("No Location column.")
        else:
            by_loc = (
                bookings_all.groupby(LOC, dropna=False)
                .agg(
                    guest_bookings=("Confirmation code", "count"),
                    unique_guest_names=("Photo ID Name", pd.Series.nunique),
                    total_payout=(
                        PAYOUT,
                        lambda s: pd.to_numeric(s, errors="coerce").sum(skipna=True),
                    ),
                    median_payout=(PAYOUT, lambda s: pd.to_numeric(s, errors="coerce").median()),
                )
                .reset_index()
                .sort_values("guest_bookings", ascending=False)
            )
            st.subheader("Guest bookings & payout by resort")
            st.dataframe(by_loc, width="stretch", height=340)
            fig = px.bar(
                by_loc.head(25),
                x=LOC,
                y="guest_bookings",
                title="Top 25 resorts by booking count",
            )
            fig.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(fig, width="stretch")

        uu = resort_unit_payout_stats(bookings_all)
        if not uu.empty:
            st.subheader("Unit type × resort: bookings & payout")
            st.caption("See which **Unit type** drives revenue at each **Location**.")
            resort_pick = st.selectbox(
                "Filter resort (optional)",
                ["(All)"] + sorted(uu["Location"].dropna().unique().tolist(), key=str.lower),
            )
            show_uu = uu if resort_pick == "(All)" else uu[uu["Location"] == resort_pick]
            st.dataframe(show_uu.head(80), width="stretch", height=380)
            top_units_global = (
                bookings_all.groupby("Unit type", dropna=False)
                .agg(
                    bookings=("Confirmation code", "count"),
                    revenue=(
                        PAYOUT,
                        lambda s: pd.to_numeric(s, errors="coerce").sum(skipna=True),
                    ),
                )
                .reset_index()
                .sort_values("revenue", ascending=False)
                if "Unit type" in bookings_all.columns
                else pd.DataFrame()
            )
            if not top_units_global.empty:
                fig_u = px.bar(top_units_global.head(20), x="Unit type", y="revenue", title="Top unit types by revenue")
                fig_u.update_layout(xaxis_tickangle=-35)
                st.plotly_chart(fig_u, width="stretch")

        if "Channel" in bookings_all.columns:
            ch = (
                bookings_all.groupby("Channel", dropna=False)
                .agg(
                    bookings=("Confirmation code", "count"),
                    revenue=(
                        PAYOUT,
                        lambda s: pd.to_numeric(s, errors="coerce").sum(skipna=True),
                    ),
                )
                .reset_index()
                .sort_values("bookings", ascending=False)
            )
            st.subheader("Channel mix")
            st.dataframe(ch, width="stretch", height=240)

        detail_cols = [
            c
            for c in [
                LOC,
                "Photo ID Name",
                "Guests",
                "Check-in",
                "Check-out",
                "_stay_nights",
                "Unit type",
                "Listing",
                PAYOUT,
                "Confirmation code",
                "_booking_bucket",
            ]
            if c in bookings_all.columns
        ]
        st.subheader("Guest rows (latest check-ins)")
        st.dataframe(
            bookings_all[detail_cols].sort_values("Check-in", ascending=False).head(350),
            width="stretch",
            height=320,
        )

    # ----- Check-in & seasons -----
    with tab_cal:
        st.markdown(
            "**Travel dates** (when guests stay). Use this for seasonality by resort. "
            "Different from **Booked on** in the *Booking dates* tab."
        )
        seas = resort_season_checkin_stats(bookings_all)
        months = resort_checkin_month_stats(bookings_all)
        hot = resort_top_checkin_dates(bookings_all, min_bookings=1)

        if not seas.empty:
            st.subheader("Bookings & payout by resort × check-in quarter")
            _loc_list = sorted(seas["Location"].dropna().unique().tolist(), key=str.lower)
            rp = st.multiselect(
                "Resorts to chart",
                _loc_list,
                default=_loc_list[: min(5, len(_loc_list))],
            )
            sub_s = seas[seas["Location"].isin(rp)] if rp else seas
            fig_s = px.bar(
                sub_s,
                x="_cq",
                y="bookings",
                color="Location",
                barmode="group",
                title="Booking count by check-in quarter",
            )
            st.plotly_chart(fig_s, width="stretch")
            st.dataframe(seas.sort_values(["Location", "_cq"]), width="stretch", height=300)

        if not months.empty:
            st.subheader("Check-in month volume (all resorts)")
            m_all = (
                months.groupby("_ym", dropna=False)
                .agg(bookings=("bookings", "sum"), total_payout=("total_payout", "sum"))
                .reset_index()
            )
            fig_m = px.line(m_all, x="_ym", y="bookings", markers=True, title="Total bookings by check-in month")
            fig_m.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_m, width="stretch")

        if not hot.empty:
            st.subheader("Busiest check-in dates by resort (with payout)")
            st.caption(
                "Each row is a **calendar check-in date** at a **Location**: how many guest rows start then and total payout."
            )
            resort_hot = st.selectbox(
                "Pick resort for date detail",
                sorted(hot["Location"].dropna().unique().tolist(), key=str.lower),
                key="hot_date_resort",
            )
            hh = hot[hot["Location"] == resort_hot].head(40)
            st.dataframe(hh, width="stretch", height=380)
            fig_h = px.bar(
                hh.head(20),
                x="Check-in",
                y="bookings",
                title=f"Top check-in dates — {resort_hot}",
            )
            fig_h.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(fig_h, width="stretch")

    # ----- Booking dates -----
    with tab_tr:
        if booked.empty:
            st.warning("No **Booked on** dates.")
        else:
            booked["_month"] = booked["Booked on"].dt.to_period("M").astype(str)
            booked["_week"] = booked["Booked on"].dt.to_period("W").astype(str)
            booked["_dow"] = booked["Booked on"].dt.day_name()
            monthly = booked.groupby("_month").size().reset_index(name="bookings")
            weekly = booked.groupby("_week").size().reset_index(name="bookings")
            dow_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
            dow_c = booked["_dow"].value_counts().reindex(dow_order).dropna().reset_index()
            dow_c.columns = ["Weekday", "bookings"]

            st.subheader("When bookings were recorded (**Booked on**)")
            fig_mm = px.bar(monthly, x="_month", y="bookings", title="Monthly")
            st.plotly_chart(fig_mm, width="stretch")
            fig_ww = px.line(weekly, x="_week", y="bookings", markers=True, title="Weekly")
            fig_ww.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_ww, width="stretch")
            fig_dd = px.bar(dow_c, x="Weekday", y="bookings", title="Day of week")
            st.plotly_chart(fig_dd, width="stretch")

            if "_booking_bucket" in booked.columns:
                mb = (
                    booked.groupby(["_month", "_booking_bucket"])
                    .size()
                    .reset_index(name="n")
                )
                fig_mb = px.bar(mb, x="_month", y="n", color="_booking_bucket", title="Monthly bookings by bucket")
                fig_mb.update_layout(xaxis_tickangle=-35)
                st.plotly_chart(fig_mb, width="stretch")

            peak = monthly.sort_values("bookings", ascending=False).iloc[0]
            st.metric("Busiest month", str(peak["_month"]), f"{int(peak['bookings'])} bookings")

    # ----- Stay length -----
    with tab_stay:
        sn = pd.to_numeric(bookings_all["_stay_nights"], errors="coerce").dropna()
        if sn.empty:
            st.warning("Cannot compute nights from Check-in / Check-out.")
        else:
            st.markdown("**Nights** = checkout − check-in (calendar days). **Night preference** = how often guests pick each length.")
            m1, m2 = st.columns(2)
            m1.metric("Median nights", f"{float(sn.median()):.1f}")
            m2.metric("Mean nights", f"{float(sn.mean()):.1f}")

            pref = (
                bookings_all.groupby("_stay_nights")
                .size()
                .reset_index(name="bookings")
                .sort_values("_stay_nights")
            )
            st.subheader("How many bookings at each stay length")
            fig_pf = px.bar(pref, x="_stay_nights", y="bookings", title="Nights preference (all guests)")
            st.plotly_chart(fig_pf, width="stretch")

            if LOC in bookings_all.columns:
                top_r = (
                    bookings_all.groupby(LOC)
                    .size()
                    .nlargest(12)
                    .index.tolist()
                )
                sub = bookings_all[bookings_all[LOC].isin(top_r)]
                heat = (
                    sub.groupby([LOC, "_stay_nights"])
                    .size()
                    .reset_index(name="n")
                )
                try:
                    piv = heat.pivot(index=LOC, columns="_stay_nights", values="n").fillna(0)
                    fig_ht = px.imshow(
                        piv,
                        labels=dict(x="Stay nights", y="Resort", color="Bookings"),
                        title="Stay length × resort (booking count)",
                        aspect="auto",
                    )
                    st.plotly_chart(fig_ht, width="stretch")
                except Exception:
                    st.dataframe(heat.sort_values("n", ascending=False).head(40), width="stretch")

            if "_booking_bucket" in bookings_all.columns:
                bx = (
                    bookings_all.groupby("_booking_bucket")["_stay_nights"]
                    .agg(["mean", "median", "count"])
                    .reset_index()
                )
                st.subheader("Upcoming vs completed — stay length")
                st.dataframe(bx, width="stretch", height=120)

    # ----- Pricing trends -----
    with tab_px:
        st.markdown("Guest **Total Payout ÷ nights** by **week booked** (**Booked on**).")
        if LOC in bookings_all.columns:
            resorts = sorted(
                bookings_all[LOC].dropna().unique().tolist(),
                key=lambda x: str(x).strip().lower(),
            )
            pick = st.multiselect("Resorts", resorts, default=resorts[: min(8, len(resorts))])
            sub = bookings_all[bookings_all[LOC].isin(pick)]
        else:
            sub = bookings_all

        pw = pricing_by_resort_week(sub)
        if pw.empty:
            st.info("Not enough data for weekly pricing curves.")
        else:
            fig = px.line(
                pw,
                x="_week",
                y="avg_payout_per_night",
                color=LOC,
                markers=True,
                title="Median guest $/night by week booked",
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, width="stretch")

    # ----- Recent -----
    with tab_recent:
        st.subheader("Latest by **Booked on**")
        rb = bookings_all.dropna(subset=["Booked on"]).sort_values(
            "Booked on", ascending=False
        )
        cols = [
            c
            for c in [
                "Booked on",
                LOC,
                "Photo ID Name",
                "Check-in",
                "Check-out",
                PAYOUT,
                "Confirmation code",
                "_booking_bucket",
                "Unit type",
            ]
            if c in rb.columns
        ]
        st.dataframe(rb[cols].head(120), width="stretch", height=480)


if __name__ == "__main__":
    main()
