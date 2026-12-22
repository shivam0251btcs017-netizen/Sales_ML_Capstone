import re
import numpy as np
import pandas as pd

CLASS_TARGET = "deal_won"
REG_TARGET = "final_deal_revenue"
ID_COLUMNS = ["deal_id", "sales_rep_id"]

def parse_money(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().replace(",", "")
    # Support currency signs and K/M suffixes, without treating arbitrary text as zero.
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*([kKmM]?)", s)
    if not match:
        return np.nan
    number = float(match.group(1))
    suffix = match.group(2).lower()
    return number * (1000 if suffix == "k" else 1000000 if suffix == "m" else 1)

def normalize_target(series):
    mapping = {
        "won": 1, "win": 1, "yes": 1, "1": 1, "true": 1,
        "lost": 0, "loss": 0, "no": 0, "0": 0, "false": 0
    }
    return series.astype(str).str.strip().str.lower().map(mapping)

def clean_dataset(raw: pd.DataFrame, drop_duplicates=True):
    df = raw.copy()
    df.columns = (df.columns.astype(str).str.strip().str.lower()
                  .str.replace(r"\s+", "_", regex=True))
    audit = {
        "original_rows": int(len(df)),
        "original_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": df.isna().sum().to_dict(),
    }
    if drop_duplicates:
        df = df.drop_duplicates()
    df = df.reset_index(drop=True)

    if "deal_amount_quoted" in df:
        df["deal_amount_quoted"] = df["deal_amount_quoted"].map(parse_money)

    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col not in ["date_of_deal_creation", CLASS_TARGET]:
            df[col] = df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)

    # Explicit known typo fixes from the project brief.
    if "lead_source" in df:
        df["lead_source"] = df["lead_source"].replace({
            "Referal": "Referral", "referal": "Referral",
            "Outboud": "Outbound", "outboud": "Outbound"
        })
    if "industry" in df:
        df["industry"] = df["industry"].str.title()
    if "competitor_involved" in df:
        df["competitor_involved"] = df["competitor_involved"].str.title()

    if "date_of_deal_creation" in df:
        # Mixed date formats: coerce unparseable values to missing; date-derived features are safe.
        parsed = pd.to_datetime(df["date_of_deal_creation"], errors="coerce", format="mixed", dayfirst=True)
        df["deal_creation_year"] = parsed.dt.year
        df["deal_creation_month"] = parsed.dt.month
        df["deal_creation_dayofweek"] = parsed.dt.dayofweek
        df = df.drop(columns=["date_of_deal_creation"])

    for col in ["sales_cycle_days", "deal_amount_quoted"]:
        if col in df:
            df.loc[pd.to_numeric(df[col], errors="coerce") < 0, col] = np.nan

    if "deal_won" in df:
        df["deal_won"] = normalize_target(df["deal_won"])

    audit["cleaned_rows"] = int(len(df))
    audit["cleaned_missing_by_column"] = df.isna().sum().to_dict()
    return df, audit

def make_feature_frame(df: pd.DataFrame, target: str):
    excluded = set(ID_COLUMNS + [CLASS_TARGET, REG_TARGET])
    if target == CLASS_TARGET:
        excluded.discard(CLASS_TARGET)
    elif target == REG_TARGET:
        excluded.discard(REG_TARGET)
    X = df.drop(columns=[c for c in excluded if c in df.columns], errors="ignore").copy()
    y = df[target].copy()
    # Avoid any non-feature ID fields and keep only rows with a valid target.
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    for col in X.select_dtypes(include="object").columns:
        X[col] = X[col].astype("string")
    return X, y
