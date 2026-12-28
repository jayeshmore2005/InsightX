"""Reproducible analytics and allowlisted query tools; never execute AI code."""

from __future__ import annotations
import re
import numpy as np
import pandas as pd
from .cleaning import measures, quality, TOKENS
from .datesafe import parse_dates, year_fields


def dates(df):
    result = []
    for c in df:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            result.append(c)
        elif re.search(r"date|timestamp", c, re.I):
            sample = df[c].dropna().head(100)
            if (
                len(sample)
                and parse_dates(sample)
                .notna()
                .any()
            ):
                result.append(c)
    return result


def group_summary(df, group, value=None, agg="sum"):
    if group not in df:
        raise ValueError("Invalid group column.")
    g = df.groupby(group, dropna=False, observed=True)
    if agg == "count":
        result = g.size()
    elif agg == "nunique" and value in df:
        result = g[value].nunique()
    elif value not in measures(df):
        raise ValueError("Select a numeric measure.")
    elif agg == "sum":
        result = g[value].sum(min_count=1)
    elif agg in ("mean", "median", "min", "max", "nunique"):
        result = getattr(g[value], agg)()
    else:
        raise ValueError("Unsupported aggregation.")
    return (
        result.rename("result")
        .rename_axis("result (group)" if group == "result" else group)
        .reset_index()
        .sort_values("result", ascending=False, na_position="last")
    )


def default_aggregation(column):
    """Default only to sum for known additive business measures."""
    n = re.sub(r"[^a-z0-9]+","_",str(column).lower())
    return "sum" if n in {"sales","revenue","profit","quantity","units","amount","total_sales","total_revenue","total_profit","total_amount","sales_amount"} else "mean"

def monthly(df, date, value=None, frequency="MS", agg="sum"):
    if date not in df or (value is not None and value not in measures(df)):
        raise ValueError("Select valid date and numeric columns.")
    d = parse_dates(df[date]).dt.tz_localize(None)
    x = pd.DataFrame({"date":d,"value":df[value] if value is not None else 1}).dropna(subset=["date"])
    if x.empty:
        raise ValueError("No unambiguous date values. Parse dates in Manual cleaning.")
    r=x.set_index("date").resample(frequency)["value"]
    if value is None:
        result=r.sum(min_count=1)
    elif agg=="sum":
        result=r.sum(min_count=1)
    elif agg in ("mean","median","min","max"):
        result=getattr(r,agg)()
    else:
        raise ValueError("Unsupported trend aggregation.")
    return result.rename("value").reset_index()


def query(df, plan):
    """Validates bounded declarative plans. No arbitrary Python or SQL."""
    if not isinstance(plan, dict) or set(plan)-{"op","column","group","agg","filters","limit"}:
        raise ValueError("Invalid or unsupported query plan fields.")
    op = plan.get("op")
    col = plan.get("column")
    group = plan.get("group")
    allowed = {
        "rows",
        "columns",
        "missing",
        "duplicates",
        "sum",
        "mean",
        "median",
        "min",
        "max",
        "nunique",
        "count",
        "group",
        "trend",
    }
    if op not in allowed:
        raise ValueError("Unsupported query operation.")
    filtered = df
    filters = plan.get("filters", [])
    if not isinstance(filters, list) or len(filters) > 3:
        raise ValueError("At most three filters allowed.")
    for f in filters:
        if not isinstance(f, dict) or set(f)-{"column","op","value"} or f.get("column") not in filtered:
            raise ValueError("Unknown filter column.")
        s = filtered[f["column"]]
        val = f.get("value")
        kind = f.get("op", "eq")
        if not isinstance(val, (str, int, float, bool)):
            raise ValueError("Filter value must be scalar.")
        if kind == "year":
            if isinstance(val,bool) or not re.fullmatch(r"\d{4}",str(val)):
                raise ValueError("Year filter requires a four-digit year.")
            if f["column"] in year_fields(df):
                mask=s.eq(int(val))
            elif f["column"] in dates(df):
                mask=parse_dates(s).dt.year.eq(int(val))
            else:
                raise ValueError("Select a recognized date or year column.")
        elif kind == "eq":
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                try:
                    target=float(val)
                    if not np.isfinite(target): raise ValueError()
                    mask=s.eq(target)
                except (TypeError, ValueError):
                    raise ValueError("Numeric equality requires a finite number.")
            else:
                mask = s.astype("string").str.casefold().eq(str(val).casefold())
        elif kind in ("gt", "lt", "ge", "le"):
            x = pd.to_numeric(s, errors="coerce")
            if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                raise ValueError("Numeric comparison requires a numeric column.")
            v = float(val)
            if not np.isfinite(v): raise ValueError("Filter value must be finite.")
            mask = {"gt": x.gt(v), "lt": x.lt(v), "ge": x.ge(v), "le": x.le(v)}[kind]
        else:
            raise ValueError("Unsupported filter.")
        filtered = filtered.loc[mask.fillna(False)]
    meta = f"Based on {len(filtered):,} matching rows (of {len(df):,})."
    if op == "rows":
        value = len(filtered)
    elif op == "columns":
        value = len(filtered.columns)
    elif op == "missing":
        if col is None:
            value=quality(filtered)["missing"]
        elif col in filtered:
            z=filtered[col].astype("string").str.strip()
            value=int((z.isna()|z.eq("").fillna(False)|z.str.lower().isin(TOKENS)).sum())
        else: raise ValueError("Unknown column for missing values.")
    elif op == "duplicates":
        value = int(filtered.duplicated().sum())
    elif op == "group":
        agg = plan.get("agg", "count")
        result = group_summary(filtered, group, col, agg).head(
            max(1, min(50, int(plan.get("limit", 10))))
        )
        return {
            "summary": f"{agg.title()} by {group}. {meta} Showing up to {len(result)} groups.",
            "table": result,
        }
    elif op == "trend":
        if group not in dates(df) or (
            col is not None and col not in measures(filtered)
        ):
            raise ValueError("Select valid date and numeric columns.")
        if filtered.empty:
            return {"summary": "No matching rows. " + meta, "table": pd.DataFrame(columns=["date","value"])}
        return {
            "summary": f"Monthly {'sum of '+col if col else 'row count'}. {meta} Missing months remain null.",
            "table": monthly(filtered, group, col),
            "note": f"{int(parse_dates(filtered[group]).isna().sum())} missing/invalid/ambiguous dates excluded.",
        }
    else:
        if col not in filtered:
            raise ValueError("Select a real column.")
        s = filtered[col]
        if op in ("sum", "mean", "median", "min", "max") and col not in measures(
            filtered
        ):
            raise ValueError("Numeric measure required.")
        value = s.sum(min_count=1) if op == "sum" else getattr(s, op)()
    if pd.isna(value):
        value = "Not available"
    return {
        "summary": (
            f"{op.replace('nunique','distinct count').title()}{' of '+str(col) if col and op not in ('rows','columns','duplicates') else ''}: {value:,.6f}".rstrip(
                "0"
            ).rstrip(
                "."
            )
            if isinstance(value, (float, np.floating))
            else f"{op.replace('nunique','distinct count').title()}{' of '+str(col) if col and op not in ('rows','columns','duplicates') else ''}: {value}"
        ),
        "note": meta,
        "value": value,
    }


def local_plan(text, df):
    q = text.lower().strip().rstrip("?").strip()
    def matches(part):
        return [c for c in sorted(df.columns,key=len,reverse=True) if
                re.search(r"(?<!\w)"+re.escape(c.lower())+r"(?!\w)",part)
                or re.search(r"(?<!\w)"+re.escape(c.replace("_"," ").lower())+r"(?!\w)",part)]
    filters=[]
    year=re.search(r"\b(?:in|for) ((?:19|20)\d{2})$",q)
    if year:
        candidates=dates(df)+year_fields(df)
        candidates=list(dict.fromkeys(candidates))
        if len(candidates)!=1:
            raise ValueError("Choose the intended date/year column in the query builder.")
        filters=[{"column":candidates[0],"op":"year","value":int(year.group(1))}]
        q=q[:year.start()].strip()
    condition_text=q
    for field in matches(q):
        for label in (field.lower(),field.lower().replace("_"," ")): condition_text=re.sub(r"(?<!\w)"+re.escape(label)+r"(?!\w)"," FIELD ",condition_text)
    if re.search(r"\b(where|excluding|except|only|after|before|between|last|above|below|greater|less|for|in|during|with|without|and|or)\b",condition_text):
        raise ValueError("Use the query builder or Gemini for complex filters.")
    parts=q.split(" by ")
    if len(parts)>2: raise ValueError("Choose one group column.")
    left=parts[0]
    m=matches(left)
    group=None
    if len(parts)==2:
        g=matches(parts[1])
        if len(g)!=1: raise ValueError("Name exactly one group column.")
        group=g[0]
        if parts[1].strip() not in {group.lower(),group.lower().replace("_"," ")}:
            raise ValueError("Use the exact group column name without extra conditions.")
    if re.search(r"\bmissing\b",left): op="missing"
    elif re.search(r"\bduplicates?\b",left): op="duplicates"
    elif re.search(r"\b(unique|distinct)\b",left): op="nunique"
    elif re.search(r"\bcolumns?\b",left) and not m: op="columns"
    elif re.search(r"\b(rows?|records?)\b",left) and not m: op="rows"
    elif re.search(r"\b(average|mean)\b",left): op="mean"
    elif re.search(r"\bmedian\b",left): op="median"
    elif re.search(r"\b(maximum|highest|max)\b",left): op="max"
    elif re.search(r"\b(minimum|lowest|min)\b",left): op="min"
    elif re.search(r"\b(sum|total)\b",left): op="sum"
    elif re.search(r"\b(count|how many)\b",left): op="count" if m else "rows"
    else: raise ValueError("Try 'total revenue', 'average car_prices_in_rupee', 'unique order_id' or 'how many rows'.")
    if len(m)>1: raise ValueError("Name exactly one measure or column.")
    col=m[0] if m else None
    # Strip the recognized operation and field, then reject any leftover unhandled words.
    rem=left
    if col:
        for label in (col.lower(),col.lower().replace("_"," ")):
            rem=re.sub(r"(?<!\w)"+re.escape(label)+r"(?!\w)"," ",rem)
    rem=re.sub(r"\b(how many|what is|what are|show me|show|give me|give|the|of|data|dataset|number|all|rows?|records?|columns?|count|sum|total|mean|average|median|max(?:imum)?|min(?:imum)?|highest|lowest|unique|distinct|missing|duplicates?|values?|cells?)\b"," ",rem)
    if rem.strip(" .,:"): raise ValueError("Unsupported condition or unclear field. Use the query builder.")
    if group:
        if op in {"missing","duplicates","columns"}: raise ValueError("This operation does not support grouping.")
        if op=="count" and col is not None: raise ValueError("Grouped count counts rows. Ask 'count rows by ...' or use distinct count.")
        agg="count" if op in {"rows","count"} else op
        if agg!="count" and col is None: raise ValueError("Name the measure.")
        return {"op":"group","column":col,"group":group,"agg":agg,"filters":filters}
    if op not in ("rows","columns","missing","duplicates") and col is None:
        raise ValueError("Name the exact measure or column.")
    if op in ("duplicates","rows","columns") and col is not None:
        raise ValueError("This operation is dataset-wide; remove the field or use the query builder.")
    return {"op":op,"column":col,"filters":filters}


def investigate(df, metric, dimension, date=None, agg=None):
    """Multi-step BI agent: profile, rank segments, compare periods, flag evidence."""
    if metric not in measures(df) or dimension not in df:
        raise ValueError("Select a measure and dimension.")
    agg=agg or default_aggregation(metric)
    if agg not in {"sum","mean","median","min","max"}: raise ValueError("Unsupported aggregation.")
    steps = []
    findings = []
    tables = {}
    q = quality(df)
    steps.append("Profile data quality")
    findings.append(
        f"Quality score {q['score']}/100; {q['missing']:,} potential missing cells and {q['duplicates']:,} exact duplicate rows. Review before decisions."
    )
    steps.append("Compute overall KPI")
    total = df[metric].sum(min_count=1) if agg=="sum" else getattr(df[metric],agg)()
    if pd.isna(total):
        raise ValueError("Selected metric contains no numeric observations.")
    findings.append(f"{agg.title()} {metric}: {total:,.2f}; {df[metric].notna().sum():,} non-null observations.")
    steps.append("Rank segments and check concentration")
    g = group_summary(df, dimension, metric, agg)
    tables["Segment ranking"] = g.head(15)
    if not g.empty and pd.notna(g.iloc[0]["result"]):
        r = g.iloc[0]
        findings.append(
            f"Highest aggregate: {r[g.columns[0]]} ({r['result']:,.2f} {metric})."
        )
        if agg=="sum" and total > 0 and (g["result"].dropna() >= 0).all():
            findings.append(
                f"Top segment accounts for {100*r['result']/total:.1f}% of total."
            )
    steps.append("Check unusual observations")
    s = df[metric].dropna()
    if len(s) >= 4:
        a, b = s.quantile([0.25, 0.75])
        spread = b - a
        if spread > 0:
            count = int(((s < a - 1.5 * spread) | (s > b + 1.5 * spread)).sum())
            findings.append(
                f"{count:,} observations exceed 1.5×IQR bounds; inspect rather than assume errors."
            )
    recommendation = "Validate the data-quality issues, then prioritize investigation of the largest segments and unusual observations."
    if date:
        steps.append(
            "Compare latest two complete calendar months and segment contributions"
        )
        dt = parse_dates(df[date]).dt.tz_localize(None)
        tables["Monthly trend"] = monthly(df, date, metric, agg=agg)
        periods = dt.dt.to_period("M")
        last = periods.max()
        if pd.notna(last):
            # Exclude most recent potentially partial month; don't invent missing months.
            a, b = last - 2, last - 1
            old = df.loc[periods.eq(a)]
            new = df.loc[periods.eq(b)]
            # The earliest observed month may also be partial.
            if len(old) and len(new) and a>periods.min():
                prev = old[metric].sum(min_count=1) if agg=="sum" else getattr(old[metric],agg)()
                curr = new[metric].sum(min_count=1) if agg=="sum" else getattr(new[metric],agg)()
                if pd.notna(prev) and pd.notna(curr):
                    findings.append(
                        f"{a}: {prev:,.2f}; {b}: {curr:,.2f}; change {curr-prev:+,.2f}. Latest month {last} excluded as possibly incomplete."
                    )
                    if prev > 0:
                        findings.append(
                            f"Relative change: {(curr-prev)/prev:+.1%}. Verify coverage of both months."
                        )
                    if agg!="sum":
                        findings.append("Segment contribution decomposition is only valid for additive sums.")
                        return {"steps":steps,"findings":findings,"tables":tables,"recommendation":recommendation}
                    group_header="result (group)" if dimension=="result" else dimension
                    x = group_summary(old, dimension, metric).set_index(group_header)[
                        "result"
                    ]
                    y = group_summary(new, dimension, metric).set_index(group_header)[
                        "result"
                    ]
                    change = pd.concat(
                        [x.rename("previous"), y.rename("current")], axis=1
                    )
                    # absent segment is zero; existing all-null segment remains unknown
                    change.loc[~change.index.isin(x.index), "previous"] = 0
                    change.loc[~change.index.isin(y.index), "current"] = 0
                    change["change"] = change.current - change.previous
                    change = change.sort_values("change")
                    tables["Segment contribution to change"] = change.reset_index()
                    valid = change.dropna(subset=["change"])
                    if curr < prev and not valid.empty:
                        findings.append(
                            f"Largest negative observed segment contribution: {valid.index[0]} ({valid.iloc[0]['change']:+,.2f}). This is descriptive, not proof of causality."
                        )
                        recommendation = f"Investigate the change in {valid.index[0]}: check volume, pricing, availability and reporting coverage before acting."
            else:
                findings.append(
                    "Two consecutive earlier months not available; period change not calculated."
                )
    return {
        "steps": steps,
        "findings": findings,
        "tables": tables,
        "recommendation": recommendation,
    }
