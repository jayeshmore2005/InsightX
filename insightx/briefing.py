"""Local, evidence-backed conclusions and business briefing."""
import pandas as pd
from .cleaning import quality, measures, protected
from .intelligence import assess
from .analytics import default_aggregation, dates, group_summary, investigate
from .datesafe import year_fields

def quality_conclusion(df, raw=None, summary=None, assessment=None):
    q=summary or quality(df)
    _, components, issues=assessment if assessment is not None else assess(df)
    checked=int(components.checked.sum())
    if checked==0:
        headline="Not enough data to assess quality."
    elif q["missing"] or q["duplicates"] or not issues.empty:
        headline=f"{q['rating']} quality ({q['score']:.2f}/100), with review items remaining."
    else:
        headline=f"{q['rating']} quality ({q['score']:.2f}/100): no issues in the applicable checks."
    details=[f"{q['rows']:,} records and {q['columns']} fields; {q['completeness']:.2f}% complete, {q['duplicates']:,} exact duplicate rows."]
    if raw is not None:
        before=quality(raw)
        change=q["score"]-before["score"]
        details.append(f"Compared with raw data: score {before['score']:.2f} → {q['score']:.2f} ({change:+.2f} points); missing cells {before['missing']:,} → {q['missing']:,}.")
        if before["rows"]!=q["rows"] or before["columns"]!=q["columns"]:
            details.append(f"Shape changed from {before['rows']:,} × {before['columns']} to {q['rows']:,} × {q['columns']}; confirm removed rows/fields were intended.")
    actions=[]
    if q["missing"]: actions.append(f"Review {q['missing']:,} missing or placeholder cells; impute only where appropriate.")
    if q["duplicates"]: actions.append(f"Review {q['duplicates']:,} exact duplicate rows against business keys before deleting.")
    for row in issues.sort_values("issues",ascending=False).itertuples():
        if "duplicate" in row.check.lower() or "missing or placeholder" in row.check.lower(): continue
        actions.append(f"{row.check}: {row.issues:,} affected check entries.")
        if len(actions)>=5: break
    if not actions: actions.append("Validate business rules, measurement units and source accuracy before using results.")
    unchecked=components.loc[components.checked.eq(0),"dimension"].tolist()
    if unchecked: details.append("Not assessed: "+", ".join(unchecked)+".")
    return {"headline":headline,"details":details,"actions":actions,
            "limitation":"This score measures configured checks, not factual accuracy or readiness for every business decision."}

def recommend_fields(df):
    numeric=measures(df); years=year_fields(df); dt=dates(df)
    nums=[c for c in numeric if df[c].notna().any() and c not in years]
    business={"revenue":0,"sales":1,"total_sales":2,"profit":3,"amount":4}
    nums.sort(key=lambda c:(business.get(str(c).lower(),5 if "price" in str(c).lower() else 9),list(df).index(c)))
    dims=[c for c in df if (c not in numeric or c in years) and not protected(df,c) and c not in dt and 2<=df[c].nunique()<=100]
    dims.sort(key=lambda c:(0 if any(x in c.lower() for x in ("category","region","fuel_type","segment","department","product_type")) else 1,df[c].nunique()))
    return nums,dims

def business_brief(df, metric=None, dimension=None, date=None, agg=None, focus="Overview"):
    """One-click investigation, with cross-segment comparisons, evidence and next actions."""
    nums,dims=recommend_fields(df)
    q=quality(df)
    result={"steps":["Evaluate data quality"],"findings":[quality_conclusion(df,summary=q)["headline"]],
            "tables":{},"recommendation":"Review quality checks before analysis.","actions":[],
            "kpis":{"Records":f"{len(df):,}","Quality score":f"{q['score']:.2f}/100"}}
    if not nums:
        result["findings"].append("No numeric measure available; review cleaning and type conversion.")
        result["actions"]=quality_conclusion(df,summary=q)["actions"]
        return result
    metric=metric or nums[0]
    dimension=dimension or (dims[0] if dims else None)
    agg=agg or default_aggregation(metric)
    if dimension is not None:
        result.update(investigate(df,metric,dimension,date,agg))
    else:
        result["steps"].append("Calculate overall metric")
    series=df[metric].dropna()
    value=series.sum() if agg=="sum" else getattr(series,agg)()
    result["kpis"]={"Records":f"{len(df):,}", f"{agg.title()} {metric}":f"{value:,.2f}","Quality score":f"{q['score']:.2f}/100"}
    result["focus"]=focus
    if dimension is None: result["findings"].append(f"{agg.title()} {metric}: {value:,.2f}, based on {len(series):,} observed values.")
    quality_actions=quality_conclusion(df,summary=q)["actions"]
    actions=[]
    result["steps"].append("Cross-check segment performance and sample sizes")
    ordered=[c for c in ([dimension] if dimension else []) + dims if c is not None]
    for c in list(dict.fromkeys(ordered))[:3]:
        # Group size is counted among rows with observed metric, not all rows.
        t=group_summary(df,c,metric,agg)
        cnt=group_summary(df.loc[df[metric].notna()],c,agg="count")
        header=t.columns[0]
        t=t.merge(cnt.rename(columns={"result":"observations"}),on=header,how="left").dropna(subset=["result"])
        t["observations"]=t["observations"].fillna(0).astype(int)
        t=t.loc[t.observations.ge(5)].reset_index(drop=True)
        if len(t)<2: continue
        top, bottom=t.iloc[0],t.iloc[-1]
        result["tables"][f"{c} comparison"]=t.head(20)
        result["findings"].append(f"{c}: {top[header]} has the highest observed {agg} ({top.result:,.2f}, n={top.observations:,}); {bottom[header]} has the lowest ({bottom.result:,.2f}, n={bottom.observations:,}). Groups with fewer than five observed values excluded.")
        gap=top.result-bottom.result
        actions.append(f"Review {top[header]} versus {bottom[header]} within {c}: observed {agg} gap {gap:,.2f}. Check sample sizes, mix and business context before acting.")
    if len(series)>=4:
        lo,hi=series.quantile([.25,.75]); spread=hi-lo
        if spread>0:
            mask=(series<lo-1.5*spread)|(series>hi+1.5*spread)
            n=int(mask.sum())
            result["kpis"]["IQR flags"]=f"{n:,}"
            result["findings"].append(f"{n:,} unusual {metric} observations; IQR bounds {lo-1.5*spread:,.2f} to {hi+1.5*spread:,.2f}.")
            if n: actions.append(f"Inspect flagged {metric} values; confirm valid extremes instead of automatically removing them.")
    if focus=="Data quality":
        actions=quality_actions+actions
        result["findings"]=quality_conclusion(df,summary=q)["details"]+result["findings"]
    elif focus=="Segment performance":
        actions=actions+quality_actions
        result["findings"].append("Compare segment observations along with metric values; large and small groups may not be directly comparable.")
    else: actions=actions+quality_actions
    result["actions"]=list(dict.fromkeys(actions))[:6]
    result["recommendation"]=result["actions"][0] if result["actions"] else "Review the evidence and validate business context."
    return result
