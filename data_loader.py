"""Load WorldMark reservations and guest booking spreadsheets."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd


DEFAULT_RESERVATIONS = Path(
    r"C:\Users\subod\Hot Tub Resorts LLC\Worldmark - Documents\Operations"
    r"\july_2023_email_scraping\2025_wm_inventory_reservations_details.xlsx"
)
DEFAULT_GUEST_BOOK = Path(
    r"C:\Users\subod\Hot Tub Resorts LLC\Worldmark - Documents\Operations"
    r"\Confirmed Bookings Guest Reservation Tracking.xlsx"
)


def _safe_read_excel(path: Path, **kwargs) -> pd.DataFrame:
    """Read xlsx; if permission denied (common with OneDrive), copy to TEMP first."""
    try:
        return pd.read_excel(path, **kwargs)
    except PermissionError:
        suffix = path.suffix or ".xlsx"
        tmp = Path(tempfile.gettempdir()) / f"wm_dash_{path.name}"
        shutil.copy2(path, tmp)
        return pd.read_excel(tmp, **kwargs)


def normalize_code(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.upper()
    s = s.replace({"NAN": pd.NA, "NONE": pd.NA, "": pd.NA})
    return s


def load_reservations(path: Path | None = None) -> pd.DataFrame:
    p = Path(path or DEFAULT_RESERVATIONS)
    df = _safe_read_excel(p)
    df.columns = [str(c).strip() for c in df.columns]
    if "resort" in df.columns:
        df["resort"] = df["resort"].map(
            lambda v: pd.NA if pd.isna(v) else str(v).strip()
        )
    if "guest confirmation code" in df.columns:
        df["_conf_norm"] = normalize_code(df["guest confirmation code"])
    else:
        df["_conf_norm"] = pd.NA
    rented_col = "rented?"
    if rented_col in df.columns:
        raw = df[rented_col]
        stripped = raw.astype(str).where(raw.notna(), other="").str.strip()
        stripped_lower = stripped.str.lower()
        has_guest = df["_conf_norm"].notna()
        is_empty = raw.isna() | (stripped == "")
        explicit_no = stripped_lower.isin(["no", "n", "false", "0"])
        has_rented_note = ~is_empty & ~explicit_no
        df["_is_rented"] = has_guest | has_rented_note
    else:
        df["_is_rented"] = df["_conf_norm"].notna()
    return df


def load_guest_bookings(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (upcoming, completed) from standard sheet names."""
    p = Path(path or DEFAULT_GUEST_BOOK)
    xl = pd.ExcelFile(p)
    names = {n.strip().lower(): n for n in xl.sheet_names}

    def pick(*candidates: str) -> str | None:
        for c in candidates:
            key = c.strip().lower()
            if key in names:
                return names[key]
        return None

    # User mentioned sheet "wm"; this workbook uses split sheets.
    upcoming_name = pick("upcoming bookings", "wm")
    completed_name = pick("completed", "wm")

    if upcoming_name is None or completed_name is None:
        raise ValueError(
            f"Expected sheets 'upcoming bookings' and 'completed' in {p}. "
            f"Found: {xl.sheet_names}"
        )

    upcoming = _safe_read_excel(p, sheet_name=upcoming_name)
    # Completed sheet may have corrupted trailing columns from Excel spills.
    raw_completed = _safe_read_excel(p, sheet_name=completed_name, header=0)
    n_good = 0
    for c in raw_completed.columns:
        if isinstance(c, str) and not c.startswith("Unnamed"):
            n_good += 1
            continue
        break
    if n_good == 0:
        n_good = min(39, raw_completed.shape[1])
    completed = raw_completed.iloc[:, :n_good].copy()

    for df in (upcoming, completed):
        df.columns = [str(c).strip() for c in df.columns]
        if "Location" in df.columns:
            df["Location"] = df["Location"].map(
                lambda v: pd.NA if pd.isna(v) else str(v).strip()
            )

    conf_col = "Confirmation code"
    for df in (upcoming, completed):
        if conf_col in df.columns:
            df["_conf_norm"] = normalize_code(df[conf_col])
        else:
            df["_conf_norm"] = pd.NA

    upcoming["_booking_bucket"] = "Upcoming"
    completed["_booking_bucket"] = "Completed"

    return upcoming, completed


def combined_bookings(upcoming: pd.DataFrame, completed: pd.DataFrame) -> pd.DataFrame:
    cols = sorted(set(upcoming.columns) | set(completed.columns))
    u = upcoming.reindex(columns=cols)
    c = completed.reindex(columns=cols)
    return pd.concat([u, c], ignore_index=True)


def parse_dates(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out
