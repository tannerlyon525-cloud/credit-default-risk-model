"""Load and clean the UCI Default of Credit Card Clients data (Taiwan, April-September 2005).

Column timing (from the dataset documentation):
  PAY_0 / BILL_AMT1 / PAY_AMT1 = September 2005 (most recent month)
  PAY_6 / BILL_AMT6 / PAY_AMT6 = April 2005 (oldest month)
  target = default payment in the *following* month (October 2005).
All candidate features are therefore observed before the outcome window.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW_XLS = ROOT / "data" / "raw" / "default of credit card clients.xls"
TARGET = "default"
SEED = 42

STATUS_COLS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]  # PAY_0 renamed to PAY_1
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
# Sensitive attributes: kept for the fairness audit only, never used as model inputs.
SENSITIVE_COLS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]


def load_raw(path: pathlib.Path = RAW_XLS) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/download_data.py")
    import warnings
    with warnings.catch_warnings():  # pandas flags xlrd as deprecated; it is still the reader for legacy .xls
        warnings.simplefilter("ignore")
        return pd.read_excel(path, header=1, engine="xlrd")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns and collapse undocumented category codes. No rows are dropped."""
    df = raw.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET}).copy()
    df = df.set_index("ID")
    # EDUCATION documented as 1=graduate school, 2=university, 3=high school, 4=others.
    # Codes 0, 5, 6 are undocumented -> map to 4 ("other/unknown").
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3]), 4)
    # MARRIAGE documented as 1=married, 2=single, 3=others; 0 is undocumented -> 3.
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2]), 3)
    df[TARGET] = df[TARGET].astype(int)
    return df


def split(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 train/validation/test split.

    Train: fit binning, models. Validation: early stopping, model selection, business cutoff.
    Test: touched once for the final reported numbers.
    """
    train, temp = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp[TARGET], random_state=seed)
    return train, val, test


def load(seed: int = SEED):
    return split(clean(load_raw()), seed)


def describe(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "default_rate": float(df[TARGET].mean()),
        "defaults": int(df[TARGET].sum()),
        "median_limit_ntd": float(df["LIMIT_BAL"].median()),
        "negative_bill_share": float((df[BILL_COLS] < 0).any(axis=1).mean()),
        "missing_values": int(df.isna().sum().sum()),
    }
