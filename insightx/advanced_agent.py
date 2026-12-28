"""Deterministic, read-only business investigation with traceable calculations."""
import numpy as np
import pandas as pd
from .briefing import business_brief, recommend_fields
from .cleaning import quality
from .analytics import default_aggregation
from .datesafe import parse_dates

def advanced_brief(df, metric=None, dimension=None, date=None, agg=None, focus="Overview"):
    r = business_brief(df, metric, dimension, date, agg, focus)
    nums, dims = recommend_fields(df)
    metric = metric or (nums[0] if nums else None)
    agg = agg or default_aggregation(metric)
    q = quality(df)
    evidence, actions = [], []
    r["hypotheses"] = []
    r["forecast_note"] = "No eligible time series. Choose a date field and an additive or average metric."
    def add(kind, finding, basis, action):
        eid = f"E{len(evidence)+1:02}"
        priority = "High" if kind in ("Risk","Quality") else "Review"
        evidence.append({"ID":eid,"Type":kind,"Priority":priority,"Finding":finding,"Evidence":basis})
        actions.append((priority,f"[{eid}] {action}"))
    add("Quality", f"Quality score {q['score']:.2f}/100; {q['missing']:,} missing cells; {q['duplicates']:,} duplicates.",
        f"Configured quality checks · {len(df):,} rows", "Validate data quality and source accuracy before decisions.")
    if metric:
        x = pd.to_numeric(df[metric],errors="coerce").replace([np.inf,-np.inf],np.nan)
        clean = x.dropna()
        for field in list(dict.fromkeys(([dimension] if dimension else []) + dims))[:3]:
            temp = pd.DataFrame({"segment":df[field],"value":x}).dropna()
            if temp.empty: continue
            t = temp.groupby("segment",observed=True)["value"].agg(["count",agg]).reset_index()
            t = t[t["count"]>=5].sort_values(agg,ascending=False)
            if len(t)<2: continue
            hi,lo=t.iloc[0],t.iloc[-1]
            gap=float(hi[agg]-lo[agg])
            name=f"Segment evidence: {field}"
            r["tables"][name]=t.head(15).copy()
            # Include lowest group too, even when the table is bounded.
            if len(t)>15: r["tables"][name]=pd.concat([t.head(14),t.tail(1)],ignore_index=True)
            add("Opportunity / review",f"{field}: {hi.segment} has highest {agg} ({hi[agg]:,.2f}); {lo.segment} lowest ({lo[agg]:,.2f}); gap {gap:,.2f}.",
                f"{name}; n={int(hi['count'])} and {int(lo['count'])}; excludes groups with fewer than 5 values",
                "Compare segment mix, volume and costs; test whether practices can transfer. High metric is not always desirable.")
            if agg=="sum" and (clean>=0).all() and clean.sum()>0:
                share=float(hi[agg]/clean.sum())
                if share>=.5:
                    add("Risk",f"{hi.segment} accounts for {share:.1%} of observed {metric} total.",f"{name}; denominator {clean.sum():,.2f} across all observed records","Review concentration exposure; the threshold is a screening heuristic, not a business limit.")
        if len(clean)>=4:
            a,b=clean.quantile([.25,.75]); spread=b-a
            if spread>0:
                low,high=a-1.5*spread,b+1.5*spread
                n=int(((clean<low)|(clean>high)).sum())
                if n:
                    r["tables"]["Outlier evidence"]=pd.DataFrame({"Band":["Below IQR","Within IQR","Above IQR"],"Records":[int((clean<low).sum()),len(clean)-n,int((clean>high).sum())]})
                    add("Risk",f"{n:,} of {len(clean):,} observed {metric} values outside IQR bounds {low:,.2f} to {high:,.2f}.","Outlier evidence; 1.5 × IQR","Inspect extremes against source records. Do not delete valid extremes.")
        correlations=[]
        for col in [c for c in nums if c!=metric][:20]:
            pair=pd.DataFrame({"target":x,"factor":pd.to_numeric(df[col],errors="coerce")}).replace([np.inf,-np.inf],np.nan).dropna()
            if len(pair)<30 or pair.nunique().min()<2: continue
            rho=pair.rank().corr().iloc[0,1]
            if np.isfinite(rho): correlations.append({"Factor":col,"Spearman rho":float(rho),"Pairs":len(pair)})
        if correlations:
            t=pd.DataFrame(correlations).sort_values("Spearman rho",key=lambda s:s.abs(),ascending=False).head(5)
            r["tables"]["Association evidence"]=t
            for row in t.head(3).itertuples(index=False,name=None):
                col,rho,n=row
                if abs(rho)>=.35:
                    r["hypotheses"].append(f"{col} may be associated with {metric} (Spearman rho={rho:+.2f}, n={n:,} complete pairs). See Association evidence; check confounding, shared formulas and business context; association is not causation.")
        if date and agg in ("sum","mean"):
            parsed=parse_dates(df[date])
            if isinstance(parsed,tuple): parsed=parsed[0]
            data=pd.DataFrame({"month":pd.to_datetime(parsed,errors="coerce",utc=True).dt.tz_localize(None).dt.to_period("M"),"value":x}).dropna()
            if len(data):
                monthly=data.groupby("month")["value"].agg(["count",agg]).sort_index()
                # Exclude edge months (possibly incomplete). Never fill missing months with zero.
                month=monthly.iloc[1:-1]
                if len(month)>=8 and (month.index[-1]-month.index[0]).n==len(month)-1:
                    y=month[agg].astype(float).to_numpy()
                    holdout=max(2,len(y)//4)
                    train=y[:-holdout]; actual=y[-holdout:]
                    baseline=np.repeat(train[-1],holdout)
                    mae=float(np.mean(np.abs(actual-baseline)))
                    last=float(y[-1]); previous=float(y[-2])
                    history=pd.DataFrame({"date":month.index.to_timestamp(),"actual":y,"forecast":np.nan})
                    future=pd.DataFrame({"date":pd.period_range(month.index[-1]+1,periods=3,freq="M").to_timestamp(),"actual":np.nan,"forecast":last})
                    r["tables"]["Forecast evidence"]=pd.concat([history,future],ignore_index=True)
                    r["forecast_note"]=f"Naive monthly {agg} baseline: {len(y)} interior months; chronological holdout {holdout} months, MAE {mae:,.2f}. Forecast is last observed interior month repeated, including any excluded trailing month; no confidence interval or guarantee. Missing dates/metrics excluded; month completeness not verified."
                    add("Trend review",f"Last two interior monthly {agg} values: {previous:,.2f} → {last:,.2f} (change {last-previous:+,.2f}).","Forecast evidence; two adjacent months","Check seasonal effects and incomplete data; compare to operational plans.")
                    add("Prediction",f"Baseline forecast {last:,.2f} per month; holdout MAE {mae:,.2f}.","Forecast evidence; chronological holdout","Use as a reference, not a promised outcome; validate with Prediction lab.")
                else: r["forecast_note"]="Forecast skipped: requires at least eight consecutive interior monthly observations; edge months are excluded and gaps are not filled."
    if not r["hypotheses"]: r["hypotheses"]=["No sufficiently supported numeric association hypothesis (minimum 30 complete pairs and absolute Spearman rho of 0.35)."]
    r["evidence"]=pd.DataFrame(evidence)
    r["action_plan"]=[f"{priority} priority — {action}" for priority,action in sorted(actions,key=lambda a:a[0]!="High")]
    r["steps"].append("Build traceable evidence, review risks and opportunities, test time-series eligibility and examine numeric associations.")
    return r
