"""Loading, validating and cleaning of the churn CSV.

Cleaning never learns statistics from the data (no mean/median filling here).
Missing values stay blank so the model pipeline can impute them using the
training split only, which prevents data leakage.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["customerID", "Contract", "tenure", "MonthlyCharges", "Churn"]
CONTRACTS = ["Month-to-month", "One year", "Two year"]
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges"]

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "?"}
CONTRACT_ALIASES = {
    "monthtomonth": "Month-to-month", "monthly": "Month-to-month",
    "oneyear": "One year", "1year": "One year",
    "twoyear": "Two year", "twoyears": "Two year", "2year": "Two year",
    "2years": "Two year",
}
CHURN_ALIASES = {
    "yes": "Yes", "y": "Yes", "1": "Yes", "1.0": "Yes", "true": "Yes",
    "no": "No", "n": "No", "0": "No", "0.0": "No", "false": "No",
}


class DataError(ValueError):
    """A problem with the CSV that the user can fix."""


@dataclass
class CleanResult:
    raw: pd.DataFrame
    cleaned: pd.DataFrame
    removed: pd.DataFrame
    log: pd.DataFrame
    stats: pd.DataFrame
    invalid: pd.DataFrame
    records_changed: int = 0
    notes: list[str] = field(default_factory=list)


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Read CSV bytes as text so that no value is converted behind our back."""
    if not content or not content.strip():
        raise DataError("The CSV file is empty.")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            df = pd.read_csv(io.BytesIO(content), dtype=str,
                             keep_default_na=False, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DataError(f"The file could not be read as CSV: {exc}") from exc
    else:
        raise DataError("Unsupported text encoding. Save the file as UTF-8 CSV.")
    if df.empty:
        raise DataError("The CSV has a header but no data rows.")
    return df


def _map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Match required columns ignoring spaces and letter case."""
    wanted = {name.lower(): name for name in REQUIRED_COLUMNS}
    rename, seen = {}, set()
    for column in df.columns:
        key = re.sub(r"\s+", "", str(column)).lower()
        target = wanted.get(key)
        if target:
            if target in seen:
                raise DataError(f"The column '{target}' appears more than once.")
            seen.add(target)
            rename[column] = target
    missing = [c for c in REQUIRED_COLUMNS if c not in seen]
    if missing:
        raise DataError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Found: {', '.join(map(str, df.columns))}.")
    return df.rename(columns=rename)


def clean_data(raw: pd.DataFrame) -> CleanResult:
    if raw is None or raw.empty:
        raise DataError("The dataset is empty.")

    log: list[dict] = []
    invalid: list[dict] = []
    changed: set[int] = set()

    def record(issue: str, column: str, rows: pd.Index, action: str) -> None:
        if len(rows):
            log.append({"Issue": issue, "Column": column,
                        "Records": len(rows), "Action taken": action})

    def note_invalid(column: str, rows: pd.Index, values: pd.Series, why: str) -> None:
        for i in rows:
            invalid.append({"CSV line": i + 2, "Column": column,
                            "Original value": values.at[i], "Problem": why})

    df = _map_columns(raw.reset_index(drop=True))
    renamed = sum(str(a) != b for a, b in zip(raw.columns, df.columns)
                  if b in REQUIRED_COLUMNS)
    notes = []
    if renamed:
        notes.append(f"{renamed} column name(s) were trimmed or re-cased.")
    extra = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    if extra:
        notes.append(f"Ignored extra column(s): {', '.join(map(str, extra))}.")
    df = df[REQUIRED_COLUMNS].fillna("").astype(str)
    original = df.copy()

    # 1. Stray spaces
    stripped = df.apply(lambda s: s.str.strip())
    for col in REQUIRED_COLUMNS:
        rows = df.index[df[col] != stripped[col]]
        record("Extra spaces", col, rows, "Trimmed")
        changed.update(rows)
    df = stripped

    # 2. Missing values
    for col in REQUIRED_COLUMNS:
        mask = df[col].str.lower().isin(MISSING_TOKENS)
        df[col] = df[col].mask(mask, np.nan)
    missing_before = df.isna().sum()

    # 3. Completely empty rows carry no information
    empty = df.index[df.isna().all(axis=1)]
    record("Completely empty row", "All", empty, "Removed")
    removed_parts = [original.loc[empty].assign(Reason="Completely empty row")]
    df = df.drop(index=empty)

    # 4. Contract categories
    present = df["Contract"].notna()
    keys = df.loc[present, "Contract"].str.lower().str.replace(r"[\s\-_]", "", regex=True)
    mapped = keys.map(CONTRACT_ALIASES)
    bad = mapped.index[mapped.isna()]
    note_invalid("Contract", bad, original["Contract"], "Unknown contract type")
    record("Unknown contract type", "Contract", bad,
           "Set to blank; imputed by the model")
    fixed = mapped.index[mapped.notna() & (mapped != df.loc[present, "Contract"])]
    record("Inconsistent spelling", "Contract", fixed, "Standardised")
    changed.update(bad)
    changed.update(fixed)
    df.loc[present, "Contract"] = mapped

    # 5. Numeric columns
    for col in NUMERIC_COLUMNS:
        text = df[col].str.replace(r"[,$₹\s]", "", regex=True)
        number = pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)
        non_numeric = df.index[df[col].notna() & number.isna()]
        negative = df.index[number < 0]
        reformatted = df.index[number.notna() & (number >= 0) & (df[col] != text)]
        note_invalid(col, non_numeric, original[col], "Not a number")
        note_invalid(col, negative, original[col], "Negative value")
        record("Not a number", col, non_numeric, "Set to blank; imputed by the model")
        record("Negative value", col, negative, "Set to blank; imputed by the model")
        record("Currency symbol or comma", col, reformatted, "Converted to number")
        changed.update(non_numeric)
        changed.update(negative)
        changed.update(reformatted)
        number.loc[negative] = np.nan
        df[col] = number.astype(float)

    # 6. Churn labels
    present = df["Churn"].notna()
    mapped = df.loc[present, "Churn"].str.lower().map(CHURN_ALIASES)
    bad = mapped.index[mapped.isna()]
    note_invalid("Churn", bad, original["Churn"], "Not Yes/No")
    record("Invalid churn value", "Churn", bad,
           "Set to blank; excluded from training")
    fixed = mapped.index[mapped.notna() & (mapped != df.loc[present, "Churn"])]
    record("Inconsistent spelling", "Churn", fixed, "Standardised to Yes/No")
    changed.update(bad)
    changed.update(fixed)
    df.loc[present, "Churn"] = mapped

    # 7. Duplicates (compared after standardising)
    exact = df.index[df.duplicated(keep="first")]
    exact = exact[df.loc[exact, "customerID"].notna()]
    record("Exact duplicate row", "All", exact, "Removed (first copy kept)")
    removed_parts.append(original.loc[exact].assign(Reason="Exact duplicate row"))
    df = df.drop(index=exact)

    conflict = df.index[df["customerID"].notna()
                        & df["customerID"].duplicated(keep="first")]
    record("Duplicate customerID with different data", "customerID", conflict,
           "Removed (first record kept). Please check these")
    removed_parts.append(original.loc[conflict].assign(
        Reason="Duplicate customerID with different data"))
    df = df.drop(index=conflict)

    # 8. Missing IDs
    no_id = df.index[df["customerID"].isna()]
    record("Missing customerID", "customerID", no_id, "Placeholder ID assigned")
    df.loc[no_id, "customerID"] = [f"MISSING-ID-LINE-{i + 2}" for i in no_id]
    changed.update(no_id)

    for col in ["Contract", *NUMERIC_COLUMNS, "Churn"]:
        rows = df.index[df[col].isna()]
        record("Blank after cleaning", col, rows,
               "Excluded from training" if col == "Churn"
               else "Kept; imputed inside the model pipeline")

    if df.empty:
        raise DataError("No usable rows remain after cleaning.")

    removed = pd.concat(removed_parts)
    removed.insert(0, "CSV line", removed.index + 2)

    missing_after = df.isna().sum()
    stats = pd.DataFrame(
        {"Before cleaning": [len(original), int(missing_before.sum()),
                             int(original.duplicated().sum()),
                             int(original["customerID"].str.strip().duplicated().sum()),
                             len(invalid)],
         "After cleaning": [len(df), int(missing_after.sum()),
                            int(df.duplicated().sum()),
                            int(df["customerID"].duplicated().sum()), 0]},
        index=["Rows", "Missing values", "Duplicate rows",
               "Repeated customer IDs", "Invalid values"])

    return CleanResult(
        raw=raw,
        cleaned=df.reset_index(drop=True),
        removed=removed.reset_index(drop=True),
        log=pd.DataFrame(log, columns=["Issue", "Column", "Records", "Action taken"]),
        stats=stats,
        invalid=pd.DataFrame(invalid, columns=["CSV line", "Column",
                                               "Original value", "Problem"]),
        records_changed=len(changed - set(removed.index) - set(empty)
                            - set(exact) - set(conflict)),
        notes=notes,
    )


def to_safe_csv(df: pd.DataFrame) -> bytes:
    """CSV export that stops spreadsheet programs running text as a formula."""
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map(
                lambda v: "'" + v if isinstance(v, str)
                and v.startswith(("=", "+", "-", "@")) else v)
    return out.to_csv(index=False).encode("utf-8-sig")
