"""Explainable data checks and conservative automatic cleaning."""

import re
import pandas as pd
from .cleaning import protected, clean, measures, text_columns, TOKENS
from .numeric import infer_numeric, index_candidates, numeric_name, name_unit
import numpy as np

WEIGHTS = {
    "Completeness": 20,
    "Uniqueness": 15,
    "Type accuracy": 15,
    "Validity": 20,
    "Consistency": 20,
    "Standardization": 10,
}
CATEGORIES = {
    "city",
    "region",
    "category",
    "product_category",
    "payment_method",
    "order_status",
    "state",
    "country",
    "status",
    "department",
    "channel",
    "segment",
}
NUMBERS = {
    "age",
    "customer_age",
    "rating",
    "review_score",
    "quantity",
    "units",
    "unit_price",
    "price",
    "cost",
    "amount",
    "sales",
    "revenue",
    "profit",
    "shipping_cost",
    "discount",
    "salary",
}


def field(c):
    return re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_")


from .datesafe import parse_dates as as_date


def assess(df, tokens=TOKENS):
    summary = {k: [0, 0] for k in WEIGHTS}
    issues = []
    date_fields = {}

    def check(k, label, bad, total):
        errors = int(bad.sum())
        total = int(total)
        summary[k][0] += errors
        summary[k][1] += total
        if errors:
            issues.append(
                dict(
                    dimension=k,
                    check=label,
                    issues=errors,
                    examples=", ".join(map(str, bad[bad.fillna(False)].index[:5])),
                )
            )

    check("Uniqueness", "Exact duplicate rows", df.duplicated(), len(df))
    indexes = index_candidates(df)
    for c, s in df.items():
        name = field(c)
        z = s.astype("string")
        t = z.str.strip()
        missing = s.isna() | t.eq("").fillna(False) | t.str.lower().isin(tokens)
        check("Completeness", f"{c} · missing or placeholder", missing, len(s))
        valid = ~missing
        if c in indexes:
            check("Standardization", f"{c} · probable exported index", pd.Series([True], index=[0]), 1)
        if not valid.any() or protected(df, c):
            continue
        if (
            name.endswith(("_date", "_timestamp"))
            or name == "date"
            or pd.api.types.is_datetime64_any_dtype(s)
        ):
            p = as_date(s)
            date_fields[name] = p
            check(
                "Type accuracy",
                f"{c} · invalid or unsupported date",
                valid & p.isna(),
                valid.sum(),
            )
            if not pd.api.types.is_datetime64_any_dtype(s):
                check(
                    "Standardization",
                    f"{c} · non-ISO dates",
                    valid & p.notna() & ~t.str.match(r"^\d{4}-\d\d-\d\d"),
                    p.notna().sum(),
                )
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) or (
            name not in CATEGORIES and (candidate := infer_numeric(s, c, missing)) is not None
        ):
            if pd.api.types.is_numeric_dtype(s):
                x = pd.to_numeric(s, errors="coerce")
                invalid = valid & ~np.isfinite(x)
                check("Type accuracy", f"{c} · nonfinite numeric values", invalid, valid.sum())
                check("Standardization", f"{c} · numeric storage", pd.Series(False,index=s.index), valid.sum())
            else:
                x = candidate["values"]
                check("Type accuracy", f"{c} · unparseable/unsafe numbers", candidate["failure_mask"], valid.sum())
                if candidate["conflict"]:
                    check("Consistency", f"{c} · {candidate['reason']}", valid, valid.sum())
                check("Standardization", f"{c} · numbers stored as text", valid, valid.sum())
                if x is None:
                    continue
            good = valid & x.notna() & np.isfinite(x)
            rule = None
            if name in {"customer_age", "age"}:
                ok = x.between(1, 120); rule = "age 1–120"
            elif name in {"review_score", "rating"}:
                ok = x.between(1, 5); rule = "rating 1–5"
            elif name in {"quantity", "units"} or name_unit(c) == "seats":
                ok = (x > 0) & (x % 1 == 0); rule = "positive whole units"
            elif name_unit(c) in {"km","cc","kg"}:
                ok = x >= 0; rule = "nonnegative measure"
            if rule:
                check("Validity", f"{c} · expected {rule}", good & ~ok, good.sum())
        elif name in CATEGORIES:
            tidy = t.str.replace(r"\s+", " ", regex=True)
            canonical = (
                tidy[valid]
                .groupby(tidy[valid].str.casefold())
                .transform(lambda g: g.value_counts().index[0])
            )
            check(
                "Standardization",
                f"{c} · spacing or casing",
                valid & z.ne(canonical.reindex(s.index)),
                valid.sum(),
            )
    for first, last in [
        ("order_date", "delivery_date"),
        ("start_date", "end_date"),
        ("order_purchase_timestamp", "order_delivered_customer_date"),
    ]:
        if first in date_fields and last in date_fields:
            x, y = date_fields[first], date_fields[last]
            ok = x.notna() & y.notna()
            check("Consistency", f"{last} before {first}", ok & (y < x), ok.sum())
    rows = []
    den = num = 0
    for name, w in WEIGHTS.items():
        errors, n = summary[name]
        score = 100 * (1 - errors / n) if n else None
        if n:
            den += w
            num += score * w
        rows.append(
            dict(
                dimension=name,
                weight=w,
                checked=n,
                issues=errors,
                score=round(score, 2) if n else None,
            )
        )
    return (
        round(num / den, 2) if den else 0,
        pd.DataFrame(rows),
        pd.DataFrame(issues, columns=["dimension", "check", "issues", "examples"]),
    )


def automatic(df, config):
    # Remove only true input duplicates, never new matches created by normalization.
    source = df.drop_duplicates().copy() if config.get("dedup", True) else df.copy()
    opts = dict(
        normalize=True,
        auto_infer=False,
        tokens=TOKENS if config.get("tokens", False) else (),
        trim=[],
        numeric_parse={},
        outlier_cols=[],
        integrity_keys=[],
    )
    category = []
    notes = []
    for c in text_columns(source):
        if protected(source, c):
            continue
        name = field(c)
        s = source[c].astype("string").str.strip().dropna()
        s = s[~s.str.lower().isin(["", *opts["tokens"]])]
        if s.empty:
            continue
        if name in CATEGORIES:
            opts["trim"].append(c)
            category.append(c)
    probable_indexes = index_candidates(df)
    if config.get("drop_index", True):
        source = source.drop(columns=probable_indexes)
    d, log, checks = clean(source, opts)
    conversions = []
    review = []
    for c in text_columns(d):
        if protected(d, c) or c in category or pd.api.types.is_bool_dtype(d[c]):
            continue
        s = d[c]
        z = s.astype("string").str.strip()
        valid = z.dropna()
        if valid.empty:
            continue
        name = field(c)
        if valid.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
            parsed = pd.to_datetime(z, format="%Y-%m-%d", errors="coerce")
            if parsed.notna().sum() == len(valid):
                d[c] = parsed
                conversions.append(f"{c}: ISO date ({len(valid)} values)")
            else:
                review.append({"rule": f"{c}: invalid ISO dates retained", "issues": int(len(valid)-parsed.notna().sum())})
            continue
        if valid.str.lower().isin(["true","false"]).all():
            d[c] = z.str.lower().map({"true":True,"false":False}).astype("boolean")
            conversions.append(f"{c}: Boolean ({len(valid)} values)")
            continue
        if name.endswith(("_date","_timestamp")) or name=="date":
            review.append({"rule": f"{c}: non-ISO date/time retained for manual review", "issues": len(valid)})
            continue
        candidate = infer_numeric(s,c)
        if candidate is None:
            continue
        if candidate["values"] is None:
            review.append({"rule": f"{c}: {candidate['reason']} ({candidate['recognized']}/{candidate['total']} parsed)", "issues": candidate["failed"] or candidate["total"]})
            continue
        d[c] = candidate["values"]
        conversions.append(f"{c}: {s.dtype} → {d[c].dtype}; {candidate['unit']}; {candidate['total']} converted; 0 failures")
    for c in probable_indexes:
        conversions.insert(0, f"{c}: probable exported index " + ("removed (raw preserved)" if config.get("drop_index",True) else "retained"))
    for item in log:
        if item["step"].startswith("4."):
            item["detail"] = "Full-column inference; IDs, leading zeros and long integers protected."
        elif item["step"].startswith("5."):
            item["detail"] = f"{len(conversions)} safe conversion/index actions; see individual audit entries." if conversions else "No safe numeric/unit conversion needed."
    for detail in conversions:
        log.append(dict(step="5. Safe parse", detail=detail, rows=len(d), columns=len(d.columns)))
    log[0].update(
        detail="Original and active input retained. Preview only.", rows=len(df), columns=len(df.columns)
    )
    log[1].update(
        detail=f"Input: {len(df):,} rows, {len(df.columns)} fields.", rows=len(df), columns=len(df.columns)
    )
    for a in log:
        if a["step"].startswith("7."):
            a["detail"] = (
                f"{len(df)-len(source)} exact input duplicates removed before standardization."
            )
    for c in category:
        s = d[c].astype("string")
        valid = s.dropna()
        if valid.nunique() > 500:
            continue
        standard = valid.groupby(valid.str.casefold()).transform(
            lambda g: g.value_counts().index[0]
        )
        n = int(valid.ne(standard).sum())
        if n:
            d.loc[standard.index, c] = standard
            notes.append(f"{c}: {n} case variants matched to the most common spelling.")
    if config.get("fill"):
        for c in category:
            count = int(d[c].isna().sum())
            if count:
                d[c] = d[c].fillna("Unknown")
                notes.append(f"{c}: {count} missing categories marked Unknown.")
        for c in measures(d):
            if not numeric_name(c) or not d[c].notna().any():
                continue
            n = int(d[c].isna().sum())
            if n:
                median = d[c].median()
                d[c] = d[c].astype(float).fillna(median)
                notes.append(
                    f"{c}: estimated {n} missing values using median {median:g}."
                )
    outliers = []
    for c in measures(d):
        if field(c) in {"year","manufacture","manufacturing_year","model_year"} or c in probable_indexes:
            continue
        s = d[c].dropna()
        s = s[np.isfinite(s)]
        if len(s) < 4:
            continue
        lo, hi = s.quantile([0.25, 0.75])
        spread = hi - lo
        if spread > 0:
            low, high = lo - 1.5 * spread, hi + 1.5 * spread
            n = int(((s < low) | (s > high)).sum())
            outliers.append(f"{c}: {n} flags; bounds [{low:.6g}, {high:.6g}]")
            if n:
                review.append({"rule": f"{c}: post-conversion IQR outliers (report only)", "issues": n})
        else:
            outliers.append(f"{c}: IQR zero; no automatic flag")
    for item in log:
        if item["step"].startswith("8."):
            item["detail"] = "Post-conversion IQR (1.5×, report only): " + ("; ".join(outliers) or "No usable numeric measures.")
        if item["step"].startswith("6. Text") and notes:
            item["detail"] += " " + " ".join(notes)
            notes = []
    _, _, issues = assess(d)
    checks = review + [
        {"rule": x["check"], "issues": x["issues"]} for x in issues.to_dict("records")
    ]
    for c in df:
        if field(c) == "order_id":
            n = int(d[c].dropna().duplicated().sum())
            if n:
                checks.append(
                    {
                        "rule": "Repeated order IDs · confirm row granularity before merging",
                        "issues": n,
                    }
                )
    for a in log:
        if a["step"].startswith("9."):
            a["detail"] = (
                f"{len(checks)} review items. Outliers and repeated keys preserved."
            )
        if a["step"].startswith("10."):
            a["detail"] = f"Preview: {len(d):,} rows. Review and commit to export."
            a["rows"] = len(d)
    return (
        d.reset_index(drop=True),
        sorted(log, key=lambda a: int(a["step"].split(".")[0])),
        checks,
    )
