"""Holdout evaluation with fit-on-training-only preprocessing."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.linear_model import Ridge, LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from .analytics import monthly, default_aggregation
from .cleaning import protected


def prepare_features(df, features):
    x = df[features].copy()
    for c in x:
        if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c]):
            x[c] = (
                pd.to_numeric(x[c], errors="coerce")
                .astype(float)
                .replace([np.inf, -np.inf], np.nan)
            )
        else:
            x[c] = x[c].astype("string").astype(object).where(x[c].notna(), np.nan)
    return x


def train(df, target, features, task, test_size=0.25, seed=42):
    if task not in ("Regression","Classification") or target not in df or any(c not in df for c in features):
        raise ValueError("Select a valid target, features and task.")
    if len(set(features))!=len(features) or any(protected(df,c) for c in list(features)+[target]):
        raise ValueError("Exclude protected identifiers and repeated feature selections.")
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("Holdout fraction must be between 0.1 and 0.5.")
    if target in features or not features:
        raise ValueError("Choose at least one feature; exclude the target.")
    if len(df) > 100_000:
        raise ValueError("Training limited to 100,000 rows. Filter or sample first.")
    y = df[target]
    if task == "Regression":
        y = pd.to_numeric(y, errors="coerce").replace([np.inf, -np.inf], np.nan)
    else:
        y = y.astype("string").replace("", pd.NA)
    mask = y.notna()
    y = y[mask].reset_index(drop=True)
    x = prepare_features(df.loc[mask], features).reset_index(drop=True)
    if len(y) < 30:
        raise ValueError("At least 30 rows with a valid target are needed.")
    if task == "Classification":
        y = y.astype(str)
        if y.nunique() < 2 or y.nunique() > 30 or y.value_counts().min() < 4:
            raise ValueError(
                "Classification requires 2–30 classes and at least 4 records per class."
            )
    if task == "Regression" and y.nunique() < 2:
        raise ValueError("Regression target is constant.")
    num = [c for c in x if pd.api.types.is_numeric_dtype(x[c])]
    cat = [c for c in x if c not in num]
    if any(x[c].nunique() > 100 for c in cat):
        raise ValueError(
            "Categorical feature exceeds 100 levels. Exclude identifiers or group categories."
        )
    # Identical feature rows must never cross the training/holdout boundary.
    groups=pd.util.hash_pandas_object(x,index=False)
    grouped=groups.duplicated().any()
    if grouped:
        if groups.nunique()<3: raise ValueError("Too few unique feature combinations for a reliable holdout.")
        splitter=GroupShuffleSplit(n_splits=20,test_size=test_size,random_state=seed)
        choices=[]
        for tr,te in splitter.split(x,y,groups):
            if len(te)<2 or len(tr)<10: continue
            if task=="Classification" and (y.iloc[tr].nunique()!=y.nunique() or y.iloc[te].nunique()!=y.nunique()): continue
            if task=="Regression" and y.iloc[tr].nunique()<2: continue
            choices.append((abs(len(te)/len(y)-test_size),tr,te))
        if not choices: raise ValueError("Cannot split repeated feature groups while preserving target coverage. Choose more informative features.")
        _,tr,te=min(choices,key=lambda v:v[0])
        xtr,xte,ytr,yte=x.iloc[tr],x.iloc[te],y.iloc[tr],y.iloc[te]
    else:
        try:
            xtr,xte,ytr,yte=train_test_split(x,y,test_size=test_size,random_state=seed,stratify=y if task=="Classification" else None)
        except ValueError as e:
            raise ValueError("Cannot produce a valid holdout with these classes and fraction. Try a larger holdout or consolidate rare classes.") from e
    if any(xtr[c].isna().all() for c in features):
        raise ValueError("A training feature is entirely missing.")

    def pipe(est):
        pre = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    num,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    cat,
                ),
            ]
        )
        return Pipeline([("pre", pre), ("model", est)])

    candidates = (
        {
            "Baseline (median)": DummyRegressor(strategy="median"),
            "Ridge": Ridge(solver="lsqr"),
            "Random forest": RandomForestRegressor(
                n_estimators=80, min_samples_leaf=3, random_state=seed, n_jobs=2
            ),
        }
        if task == "Regression"
        else {
            "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
            "Logistic regression": LogisticRegression(max_iter=1000, random_state=seed),
            "Random forest": RandomForestClassifier(
                n_estimators=80,
                min_samples_leaf=3,
                random_state=seed,
                n_jobs=2,
                class_weight="balanced",
            ),
        }
    )
    # User sees holdout comparison; scores are exploratory, not independent final validation.
    rows = []
    models = {}
    preds = {}
    for name, est in candidates.items():
        p = pipe(est)
        p.fit(xtr, ytr)
        yp = p.predict(xte)
        models[name] = p
        preds[name] = yp
        if task == "Regression":
            rows.append(
                {
                    "model": name,
                    "MAE": mean_absolute_error(yte, yp),
                    "RMSE": root_mean_squared_error(yte, yp),
                    "R2": r2_score(yte, yp),
                }
            )
        else:
            rows.append(
                {
                    "model": name,
                    "Accuracy": accuracy_score(yte, yp),
                    "Balanced accuracy": balanced_accuracy_score(yte, yp),
                    "Macro F1": f1_score(yte, yp, average="macro", zero_division=0),
                }
            )
    scores = pd.DataFrame(rows).sort_values(
        "MAE" if task == "Regression" else "Macro F1", ascending=task == "Regression"
    )
    best = scores.iloc[0]["model"]
    model = models[best]
    yp = preds[best]
    sample = xte.sample(min(1000, len(xte)), random_state=seed)
    perm = permutation_importance(
        model,
        sample,
        yte.loc[sample.index],
        n_repeats=3,
        random_state=seed,
        scoring="neg_mean_absolute_error" if task == "Regression" else "f1_macro",
        n_jobs=1,
    )
    result = {
        "scores": scores,
        "best": best,
        "model": model,
        "features": features,
        "task": task,
        "split_method": "Grouped identical feature rows" if grouped else "Random stratified" if task=="Classification" else "Random holdout",
        "training": len(xtr),
        "testing": len(xte),
        "predictions": pd.DataFrame({"actual": yte.to_numpy(), "predicted": yp}),
        "importance": pd.DataFrame(
            {"feature": features, "importance": perm.importances_mean}
        ).sort_values("importance", ascending=False),
    }
    if task == "Classification":
        labels = sorted(y.unique())
        result["confusion"] = pd.DataFrame(
            confusion_matrix(yte, yp, labels=labels), index=labels, columns=labels
        )
    return result


def forecast(df, date, value, horizon=6, agg=None):
    if not isinstance(horizon,int) or not 1<=horizon<=12: raise ValueError("Forecast horizon must be 1–12 months.")
    agg=agg or default_aggregation(value)
    m = monthly(df, date, value, agg=agg)
    # First and last may be partial months; exclude them.
    m = m.iloc[1:-1].reset_index(drop=True)
    if len(m) < 8 or m.value.isna().any():
        raise ValueError(
            "Need at least 8 consecutive complete monthly observations (excluding boundary months), no missing periods."
        )
    y = m.value.to_numpy()
    n = len(y)
    k = max(2, n // 4)
    x = np.arange(n).reshape(-1, 1)
    model = LinearRegression().fit(x[:-k], y[:-k])
    linear = model.predict(x[-k:])
    naive = np.repeat(y[-k - 1], k)
    scores = pd.DataFrame(
        [
            {"model": "Linear trend", "MAE": mean_absolute_error(y[-k:], linear)},
            {"model": "Last value", "MAE": mean_absolute_error(y[-k:], naive)},
        ]
    ).sort_values("MAE")
    best = scores.iloc[0].model
    future = np.arange(n, n + horizon).reshape(-1, 1)
    pred = (
        LinearRegression().fit(x, y).predict(future)
        if best == "Linear trend"
        else np.repeat(y[-1], horizon)
    )
    return {
        "aggregation": agg,
        "history": m,
        "forecast": pd.DataFrame(
            {
                "date": pd.date_range(
                    m.date.iloc[-1] + pd.offsets.MonthBegin(),
                    periods=horizon,
                    freq="MS",
                ),
                "forecast": pred,
            }
        ),
        "scores": scores,
        "best": best,
        "holdout": pd.DataFrame(
            {
                "date": m.date.iloc[-k:],
                "actual": y[-k:],
                "linear": linear,
                "naive": naive,
            }
        ),
    }


def segment(df, features, k):
    if len(df) < k or len(df) > 100000 or not features:
        raise ValueError("Select numeric features and  k ≤ rows ≤ 100,000.")
    x = df[features].astype(float).replace([np.inf, -np.inf], np.nan)
    if x.isna().all().any():
        raise ValueError("A selected column is entirely missing.")
    if x.fillna(x.median()).drop_duplicates().shape[0]<k:
        raise ValueError("Fewer distinct feature combinations than requested clusters. Reduce k or change features.")
    p = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", KMeans(n_clusters=k, n_init=10, random_state=42)),
        ]
    )
    labels = p.fit_predict(x)
    if len(set(labels)) < k:
        raise ValueError("Fewer distinct feature combinations than requested clusters. Reduce k or change features.")
    out = df.copy()
    name = "insightx_cluster"
    while name in out:
        name += "_new"
    out[name] = labels
    return out, out.groupby(name)[features].mean(), name
