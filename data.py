"""Heart Disease ma'lumotlarini o'qish va tayyorlash."""
from pathlib import Path

import numpy as np
import pandas as pd

CSV = Path(__file__).with_name("heart.csv")

MAPS = {
    "sex": {"female": 0, "male": 1},
    "cp": {"typical angina": 0, "atypical angina": 1, "non-anginal": 2, "asymptomatic": 3},
    "fbs": {"false": 0, "true": 1},
    "restecg": {"normal": 0, "st-t abnormality": 1, "lv hypertrophy": 2},
    "exang": {"false": 0, "true": 1},
    "slope": {"upsloping": 0, "flat": 1, "downsloping": 2},
    "thal": {"normal": 0, "fixed defect": 1, "reversable defect": 2},
}


def load_data():
    """X (bo'sh qiymatlar NaN holida) va y ni qaytaradi: 0 = sog'lom, 1 = kasallik."""
    df = pd.read_csv(CSV).rename(columns={"thalch": "thalach"})
    df = df.drop(columns=["id", "dataset"])

    for col, mapping in MAPS.items():
        df[col] = df[col].astype(str).str.strip().str.lower().map(mapping)

    # Xolesterin yoki qon bosimi 0 bo'lishi mumkin emas, bu o'lchanmagan qiymat
    df[["chol", "trestbps"]] = df[["chol", "trestbps"]].replace(0, np.nan)

    y = (df.pop("num") > 0).astype(int).to_numpy()
    return df.astype(float), y


def fill_missing(X_train, X_test):
    """Bo'sh joylarni faqat train medianasi bilan to'ldiradi, test ma'lumoti sizib o'tmaydi."""
    median = X_train.median()
    return X_train.fillna(median), X_test.fillna(median)


def split(X, y, test_size=0.2, seed=42):
    idx = np.random.RandomState(seed).permutation(len(X))
    cut = int(len(X) * (1 - test_size))
    train, test = idx[:cut], idx[cut:]
    X_train, X_test = fill_missing(X.iloc[train], X.iloc[test])
    return X_train, X_test, y[train], y[test]
