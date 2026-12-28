"""Consistent, conservative date interpretation for analytics and queries."""
import pandas as pd

def parse_dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, errors="coerce", utc=True)
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return pd.Series(pd.NaT,index=s.index,dtype="datetime64[ns, UTC]")
    z=s.astype("string").str.strip()
    iso=z.str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])").fillna(False)
    out=pd.to_datetime(z.where(iso),format="ISO8601",errors="coerce",utc=True)
    # Ambiguous day/month strings are deliberately not guessed. Use Manual to resolve.
    parts=z.str.extract(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
    first=pd.to_numeric(parts[0],errors="coerce")
    second=pd.to_numeric(parts[1],errors="coerce")
    dmy=(first>12)&second.between(1,12)
    mdy=(second>12)&first.between(1,12)
    out=out.fillna(pd.to_datetime(z.where(dmy),format="%d/%m/%Y",errors="coerce",utc=True))
    out=out.fillna(pd.to_datetime(z.where(mdy),format="%m/%d/%Y",errors="coerce",utc=True))
    return out

def year_fields(df):
    return [c for c in df if str(c).lower().replace(" ","_") in {"year","manufacture","manufacturing_year","manufacture_year","model_year","order_year","sales_year","fiscal_year"} and pd.api.types.is_numeric_dtype(df[c])]
