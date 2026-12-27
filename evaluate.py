"""5 bo'lakli kross-validatsiya: python evaluate.py"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from data import fill_missing, load_data
from models import make_scratch, make_sklearn

METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]


def scores(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return [
        accuracy_score(y, pred), precision_score(y, pred), recall_score(y, pred),
        f1_score(y, pred), roc_auc_score(y, proba),
    ]


def main():
    X, y = load_data()
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    results = {"Scratch RF": [], "Sklearn RF": []}

    for train, test in folds.split(X, y):
        X_train, X_test = fill_missing(X.iloc[train], X.iloc[test])
        for name, make in [("Scratch RF", make_scratch), ("Sklearn RF", make_sklearn)]:
            model = make()
            model.fit(X_train.to_numpy(), y[train])
            results[name].append(scores(model, X_test.to_numpy(), y[test]))

    print(f"{len(X)} bemor, 5 bo'lakli kross-validatsiya (o'rtacha ± standart og'ish)")
    for name, rows in results.items():
        rows = np.array(rows)
        print(f"\n{name}")
        for metric, mean, std in zip(METRICS, rows.mean(axis=0), rows.std(axis=0)):
            print(f"  {metric:<10} {mean:.3f} ± {std:.3f}")


if __name__ == "__main__":
    main()
