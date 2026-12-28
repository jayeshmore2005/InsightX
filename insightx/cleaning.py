"""Conservative ten-step cleaning, with detailed action logs."""

from __future__ import annotations
import re
import numpy as np
import pandas as pd
from .data import identifier

TOKENS = ("na", "n/a", "null", "none", "nil", "-", "--", "?")


def protected(df, c):
    return identifier(c) or (
        pd.api.types.is_string_dtype(df[c])
        and bool(df[c].astype("string").str.strip().str.match(r"^(?:0\d+|[+-]?\d{16,})$").any())
    )


def text_columns(df):
    return [
        c
        for c in df
        if not pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]


def measures(df):
    return [
        c
        for c in df.select_dtypes(include="number")
        if not protected(df, c)
        and not str(c).startswith("_insightx_")
        and not pd.api.types.is_bool_dtype(df[c])
    ]


def missing_audit(df, tokens=TOKENS):
    rows = []
    numeric = set(measures(df))
    for c, s in df.items():
        z = s.astype("string").str.strip()
        rows.append(
            {
                "column": c,
                "dtype": str(s.dtype),
                "role": (
                    "Protected ID"
                    if protected(df, c)
                    else "Measure" if c in numeric else "Dimension / other"
                ),
                "nulls": int(s.isna().sum()),
                "blanks": int(z.eq("").sum()),
                "tokens": int(z.str.lower().isin(tokens).sum()),
                "distinct": int(s.nunique()),
                "memory_kb": round(s.memory_usage(index=False, deep=True) / 1024, 1),
            }
        )
    return pd.DataFrame(rows)


def quality(df, tokens=TOKENS):
    audit = missing_audit(df, tokens)
    n = len(df)
    cells = df.size
    missing = int(audit[["nulls", "blanks", "tokens"]].sum().sum())
    duplicates = int(df.duplicated().sum())
    complete = 100 * (1 - missing / cells) if cells else 0
    unique = 100 * (1 - duplicates / n) if n else 0
    from .intelligence import assess

    score = assess(df, tokens)[0]
    return dict(
        rows=n,
        columns=len(df.columns),
        missing=missing,
        duplicates=duplicates,
        completeness=round(complete, 2),
        duplicate_free=round(unique, 2),
        score=score,
        rating=(
            "Excellent"
            if score >= 90
            else (
                "Good"
                if score >= 75
                else "Needs improvement" if score >= 50 else "Poor"
            )
        ),
    )


def parse_measure(s, unit):
    """Use the same strict parser as automatic mode, with a chosen unit."""
    from .numeric import parse_one
    expected={"Plain":"plain","INR":"INR","USD":"USD","EUR":"EUR","GBP":"GBP","%":"ratio","km":"km","kg":"kg","cc":"cc","seats":"seats","lakh":"indian_scale","crore":"indian_scale"}.get(unit)
    if expected is None: raise ValueError("Unknown unit.")
    def one(v):
        if pd.isna(v): return np.nan
        parsed=parse_one(v)
        if parsed is None: return np.nan
        number, family, _=parsed
        if family=="plain":
            number *= {"%":0.01,"lakh":100000,"crore":10000000}.get(unit,1)
        elif family!=expected and not (unit=="INR" and family=="indian_scale") and not (unit in ("lakh","crore") and family=="INR"):
            return np.nan
        return number if np.isfinite(number) and abs(number)<=9007199254740991 else np.nan
    return s.map(one).astype(float)


def integrity(df, keys=(), bounds=None, date_pair=None):
    findings = []
    for c in keys:
        if c in df:
            s = df[c]
            missing = int(
                (
                    s.isna()
                    | s.astype("string").str.strip().eq("").fillna(False)
                    | s.astype("string").str.strip().str.lower().isin(TOKENS)
                ).sum()
            )
            findings.append({"rule": f"{c}: required key", "issues": missing})
    if keys:
        complete = pd.Series(True,index=df.index)
        for c in keys:
            z=df[c].astype("string").str.strip()
            complete &= z.notna() & z.ne("").fillna(False) & ~z.str.lower().isin(TOKENS)
        findings.append(
            {
                "rule": "Duplicate key combinations",
                "issues": int(df.loc[complete].duplicated(list(keys)).sum()),
            }
        )
    for c, (lo, hi) in (bounds or {}).items():
        if c in df:
            s = pd.to_numeric(df[c], errors="coerce")
            findings.append(
                {
                    "rule": f"{c}: outside [{lo}, {hi}]",
                    "issues": int(((s < lo) | (s > hi)).sum()),
                }
            )
    if date_pair:
        a, b = date_pair
        from .datesafe import parse_dates
        x = parse_dates(df[a])
        y = parse_dates(df[b])
        findings.append({"rule": f"{b} earlier than {a}", "issues": int((y < x).sum())})
    return findings


def clean(df, options):
    d = df.copy(deep=True)
    log = []

    def add(step, detail):
        log.append(
            {"step": step, "detail": detail, "rows": len(d), "columns": len(d.columns)}
        )

    add("1. Backup", "Deep working copy; raw and previous version untouched.")
    add(
        "2. Inspect",
        f"{len(d)} rows; {len(d.columns)} columns; {d.memory_usage(deep=True).sum()/1024**2:.2f} MB.",
    )
    tokens = tuple(str(t).strip().lower() for t in options.get("tokens", TOKENS))
    audit = missing_audit(d, tokens)
    n = int(audit[["nulls", "blanks", "tokens"]].sum().sum())
    changed = 0
    if options.get("normalize"):
        for c in text_columns(d):
            if protected(d, c):
                continue
            s = d[c].astype("string").str.strip()
            m = (s.eq("") | s.str.lower().isin(tokens)).fillna(False)
            changed += int(m.sum())
            d.loc[m, c] = pd.NA
    add(
        "3. Missing audit",
        f"{n} potential missing cells; {changed} tokens/blanks normalized.",
    )
    inferred = []
    if options.get("auto_infer"):
        explicit = (
            set(options.get("numeric_parse", {}))
            | set(options.get("date_parse", {}))
            | set(options.get("bool_parse", []))
            | set(options.get("trim", []))
        )
        for c in text_columns(d):
            if protected(d, c) or c in explicit:
                continue
            s = d[c].astype("string").str.strip()
            valid = s.dropna()
            if (
                len(valid)
                and valid.str.len().max() <= 15
                and valid.str.match(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$").all()
            ):
                d[c] = pd.to_numeric(s, errors="raise")
                inferred.append(f"{c}: numeric")
            elif len(valid) and valid.str.match(r"^\d{4}-\d{2}-\d{2}$").all():
                p = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
                if p.notna().sum() == len(valid):
                    d[c] = p
                    inferred.append(f"{c}: ISO date")
            elif len(valid) and valid.str.lower().isin(["true", "false"]).all():
                d[c] = (
                    s.str.lower().map({"true": True, "false": False}).astype("boolean")
                )
                inferred.append(f"{c}: boolean")
    add(
        "4. Type/role inference",
        "Protected identifiers excluded; "
        + ("; ".join(inferred) if inferred else "no automatic conversions."),
    )
    for c, unit in options.get("numeric_parse", {}).items():
        if protected(d, c):
            continue
        p = parse_measure(d[c], unit)
        failures = int((d[c].notna() & p.isna()).sum())
        if failures and not options.get("coerce_failures"):
            add(
                "5. Safe parse",
                f"{c}: skipped; {failures} values failed. Review format or explicitly allow coercion.",
            )
        else:
            d[c] = p
            add(
                "5. Safe parse",
                f"{c}: parsed {unit}; failures converted to null: {failures}.",
            )
    for c, fmt in options.get("date_parse", {}).items():
        if protected(d, c):
            continue
        p = pd.to_datetime(d[c], format=fmt, errors="coerce", utc=True)
        failures = int((d[c].notna() & p.isna()).sum())
        if not failures or options.get("coerce_failures"):
            d[c] = p.dt.tz_localize(None)
            add("5. Safe parse", f"{c}: dates parsed; failures: {failures}.")
        else:
            add("5. Safe parse", f"{c}: skipped; {failures} date failures.")
    for c in options.get("bool_parse", []):
        if protected(d, c):
            continue
        p = (
            d[c]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(
                {
                    "true": True,
                    "false": False,
                    "yes": True,
                    "no": False,
                    "1": True,
                    "0": False,
                }
            )
        )
        failures = int((d[c].notna() & p.isna()).sum())
        if not failures or options.get("coerce_failures"):
            d[c] = p.astype("boolean")
            add("5. Safe parse", f"{c}: Boolean parsed; failures: {failures}.")
        else:
            add("5. Safe parse", f"{c}: skipped; {failures} Boolean failures.")
    if not any(x["step"] == "5. Safe parse" for x in log):
        add("5. Safe parse", "No selected conversions.")
    for c in options.get("trim", []):
        if protected(d, c):
            continue
        s = d[c].astype("string")
        t = s.str.strip().str.replace(r"\s+", " ", regex=True)
        casing = options.get("case", "Trim")
        if casing == "Lower":
            t = t.str.lower()
        if casing == "Upper":
            t = t.str.upper()
        d[c] = t
        add("6. Text", f"{c}: {int(s.ne(t).sum())} standardized values.")
    # Remove duplicates before imputation, which might otherwise manufacture matches.
    before = len(d)
    if options.get("exact_duplicates"):
        d = d.drop_duplicates().copy()
    subset = options.get("key_duplicates", [])
    if subset:
        valid = d[subset].notna().all(axis=1)
        for c in subset:
            z = d[c].astype("string").str.strip()
            valid &= z.ne("").fillna(False) & ~z.str.lower().isin(tokens)
        d = d.loc[
            ~(
                valid
                & d.loc[valid]
                .duplicated(subset, keep="first")
                .reindex(d.index, fill_value=False)
            )
        ]
    add("7. Duplicates", f"{before-len(d)} rows removed.")
    count = 0
    for c in measures(d):
        s = d[c]
        method = options.get("numeric_fill", "None")
        if not s.notna().any() or method == "None":
            continue
        value = (
            s.median()
            if method == "Median"
            else (
                s.mean()
                if method == "Mean"
                else s.mode().iloc[0] if method == "Mode" else 0
            )
        )
        count += int(s.isna().sum())
        d[c] = s.astype(float).fillna(value)
    for c in text_columns(d):
        if protected(d, c) or pd.api.types.is_bool_dtype(d[c]):
            continue
        s = d[c]
        method = options.get("text_fill", "None")
        if method == "Unknown":
            value = "Unknown"
        elif method == "Mode" and not s.mode().empty:
            value = s.mode().iloc[0]
        else:
            continue
        count += int(s.isna().sum())
        d[c] = s.astype("string").fillna(value)
    add(
        "3. Missing treatment",
        f"{count} null cells filled (after type conversion and duplicate handling).",
    )
    masks = pd.Series(False, index=d.index)
    bounds = {}
    details = []
    for c in options.get("outlier_cols", []):
        if c not in measures(d):
            continue
        s = d[c].dropna()
        method = options.get("outlier_method", "IQR")
        k = options.get("multiplier", 1.5)
        if method == "Domain":
            if c not in options.get("bounds", {}):
                continue
            lo, hi = options["bounds"][c]
        elif len(s) < 4 or s.nunique() < 2:
            continue
        elif method == "Z-score":
            lo, hi = s.mean() - k * s.std(ddof=0), s.mean() + k * s.std(ddof=0)
        else:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr == 0:
                continue
            lo, hi = q1 - k * iqr, q3 + k * iqr
        if lo > hi:
            raise ValueError(f"Invalid bounds for {c}")
        mask = ((d[c] < lo) | (d[c] > hi)).fillna(False)
        masks |= mask
        bounds[c] = (float(lo), float(hi))
        details.append(f"{c}: {int(mask.sum())} outside [{lo:.4g}, {hi:.4g}]")
        if options.get("outlier_action") == "Cap":
            d[c] = d[c].astype(float).clip(lo, hi)
    if bounds:
        action = options.get("outlier_action", "Report")
        if action == "Flag":
            flag = "_insightx_outlier_flag"
            while flag in d:
                flag += "_new"
            d[flag] = masks
        elif action == "Remove":
            d = d.loc[~masks]
        add(
            "8. Outliers",
            f"{action}; {int(masks.sum())} affected rows. " + "; ".join(details),
        )
    else:
        add("8. Outliers", "No applicable selected bounds.")
    if not any(x["step"] == "6. Text" for x in log):
        add("6. Text", "No text changes requested.")
    checks = integrity(
        d,
        options.get("integrity_keys", []),
        options.get("bounds", {}),
        options.get("date_pair"),
    )
    add(
        "9. Integrity",
        (
            str(checks)
            if checks
            else "No business-specific rules configured; schema preserved."
        ),
    )
    add(
        "10. Export / report",
        f"Preview ready; {quality(d,tokens)['missing']} potential missing cells remain. Commit before export.",
    )
    return d.reset_index(drop=True), log, checks
