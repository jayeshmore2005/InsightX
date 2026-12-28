"""Strict, auditable numeric inference. Full-column success or no conversion."""
import re
from decimal import Decimal, InvalidOperation
import numpy as np
import pandas as pd

NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d+)?)$")
PARTS = re.compile(r"^\s*(?:(₹|rs\.?|inr|rupees?|\$|usd|eur|€|gbp|£)\s*)?([+-]?(?:\d[\d,.]*|\.\d+))\s*([a-zA-Z%₹$€£. ]*)\s*$", re.I)
CURRENCY = {"₹":"INR","rs":"INR","rs.":"INR","inr":"INR","rupee":"INR","rupees":"INR","$":"USD","usd":"USD","eur":"EUR","€":"EUR","gbp":"GBP","£":"GBP"}
SCALES = {"lakh":100000,"lakhs":100000,"lac":100000,"lacs":100000,"crore":10000000,"crores":10000000,"cr":10000000}
UNITS = {}
for canonical, factor, aliases in [
    ("km",1,("km","kms","kilometer","kilometers","kilometre","kilometres")),
    ("km",0.001,("m","meter","meters","metre","metres")),
    ("kg",1,("kg","kgs","kilogram","kilograms")),
    ("kg",0.001,("g","gram","grams")),
    ("cc",1,("cc","cm3","ml")),
    ("cc",1000,("l","litre","litres","liter","liters")),
    ("seats",1,("seat","seats")),
    ("ratio",0.01,("%","percent","percentage")),
]:
    for alias in aliases:
        UNITS[alias] = (canonical, factor)

def name_unit(name):
    n = re.sub(r"[^a-z0-9]+","_",str(name).lower()).strip("_")
    words = set(n.split("_"))
    if words & {"inr","rupee","rupees"}: return "INR"
    if words & {"usd","eur","gbp"}: return next(iter(words & {"usd","eur","gbp"})).upper()
    if words & {"km","kms","kilometers","kilometres"}: return "km"
    if words & {"kg","kgs","kilograms"}: return "kg"
    if words & {"cc","engine"}: return "cc"
    if words & {"seat","seats"}: return "seats"
    # Bare percentages may be in percentage points, so never assume ratio.
    return None

def numeric_name(name):
    n = re.sub(r"[^a-z0-9]+","_",str(name).lower()).strip("_")
    if set(n.split("_")) & {"type","name","group","category","status","band","label","class","description","range","bucket","segment"}: return False
    return bool(name_unit(n) or set(n.split("_")) & {
        "price","prices","amount","cost","sales","revenue","profit","salary","age",
        "quantity","units","discount","rating","score","weight","distance","height",
        "length","temperature","percent","percentage","income","total","count","balance",
    })

def parse_one(value):
    """Return (base value, unit family, scale) or None; currency is never FX-converted."""
    t = str(value).strip()
    negative = t.startswith("(") and t.endswith(")")
    if negative: t = t[1:-1].strip()
    m = PARTS.fullmatch(t)
    if not m: return None
    prefix, number, suffix = m.groups()
    suffix = suffix.strip().lower().split()
    currency = CURRENCY.get((prefix or "").lower())
    if not NUMBER.fullmatch(number): return None
    digits = number.lstrip("+-").replace(",","").replace(".","")
    if len(digits.lstrip("0")) > 15: return None
    # Preserve possible leading-zero identifiers, not merely malformed values.
    if not prefix and not suffix and re.fullmatch(r"0\d+", number): return None
    factor, unit = 1, currency or "plain"
    for token in suffix:
        if token in CURRENCY:
            cur = CURRENCY[token]
            if currency: return None
            currency = cur
            if unit not in ("plain","indian_scale"): return None
            unit = cur
        elif token in SCALES:
            if factor != 1 or unit not in ("plain","INR"): return None
            factor = SCALES[token]
            unit = currency or "indian_scale"
        elif token in UNITS:
            if unit != "plain" or factor != 1: return None
            unit, factor = UNITS[token]
        else: return None
    if currency and factor in (100000,10000000) and currency != "INR": return None
    try:
        d = Decimal(number.replace(",","")) * Decimal(str(factor))
        if negative:
            if number.startswith(("+","-")): return None
            d = -d
        if not d.is_finite() or abs(d) > Decimal("9007199254740991"): return None
        if d == d.to_integral_value(): val = int(d)
        else:
            val = float(d)
            if Decimal(str(val)) != d: return None
        return val, unit, factor
    except (InvalidOperation, ValueError, OverflowError):
        return None

def infer_numeric(s, name, missing=None):
    """Review result includes full-column parse coverage and incompatible units."""
    if missing is None: missing = s.isna()
    if set(re.split(r"[^a-z0-9]+",str(name).lower())) & {"type","name","group","category","status","band","label","class","description","range","bucket","segment"}: return None
    valid = s.loc[~missing]
    if valid.empty: return None
    # Repeated values are parsed only once, preserving original row order.
    strings = valid.astype("string").str.strip()
    # Fast rejection for ordinary text/categorical fields.
    if not numeric_name(name) and not strings.str.match(r"^(?:[+\-.(₹$€£0-9]|(?:rs\.?|inr|usd|eur|gbp)\s*\d)",case=False).any(): return None
    lookup = {v:parse_one(v) for v in strings.unique()}
    parsed = strings.map(lookup)
    good = parsed.notna()
    families = {v[1] for v in lookup.values() if v is not None}
    expected = name_unit(name)
    recognized = int(good.sum())
    # Avoid treating ordinary mixed alphanumeric labels as numeric candidates.
    if not numeric_name(name) and recognized < 0.8 * len(valid): return None
    explicit = families - {"plain","indian_scale"}
    # A lone m/g/l in an otherwise unlabeled field can mean minutes/million or other units.
    short=bool(strings.str.fullmatch(r"[+-]?[\d,.]+\s*[mgl]",case=False).fillna(False).all())
    contextual=bool(set(re.split(r"[^a-z0-9]+",str(name).lower())) & {"distance","height","length","weight","mass","volume","engine","km","kg","cc"})
    if short and not contextual:
        reason = "Ambiguous standalone unit abbreviation; confirm manually"
    elif "indian_scale" in families and explicit and explicit != {"INR"}:
        reason = "Indian scale mixed with incompatible unit/currency"
    elif len(explicit) > 1:
        reason = "Mixed incompatible currencies or units"
    elif expected and explicit and explicit != {expected}:
        reason = "Unit conflicts with column label"
    elif "indian_scale" in families and expected not in (None,"INR"):
        reason = "Indian scale conflicts with column label"
    elif "plain" in families and (explicit or "indian_scale" in families) and not (
        expected and expected != "ratio" and (expected != "cc" or "cc" in re.split(r"[^a-z0-9]+",str(name).lower())) and explicit <= {expected} and ("indian_scale" not in families or expected == "INR")
    ):
        reason = "Bare and unit-labelled values mixed; confirm base unit manually"
    elif recognized != len(valid):
        reason = "Unparseable or unsafe values; whole column retained"
    else: reason = ""
    base = expected or (next(iter(explicit)) if len(explicit)==1 else ("base units" if "indian_scale" in families else "number"))
    values = None
    if not reason:
        vals = parsed.map(lambda x:x[0])
        dtype = "Int64" if all(isinstance(v,(int,np.integer)) for v in vals) else "Float64"
        values = pd.Series(pd.NA,index=s.index,dtype=dtype)
        values.loc[valid.index] = vals.to_numpy()
    failures = pd.Series(False,index=s.index)
    failures.loc[valid.index] = ~good
    return dict(values=values, unit=base, recognized=recognized, total=len(valid),
                failed=len(valid)-recognized, failure_mask=failures, reason=reason,
                conflict=bool(reason and recognized == len(valid)))

def index_candidates(df):
    """Named, complete contiguous row sequence; never infer from values alone."""
    result=[]
    if len(df)<2: return result
    for c in df:
        if not re.fullmatch(r"(?i)(?:unnamed:\s*\d+|index|level_0|row_index)",str(c).strip()): continue
        s=df[c].astype("string").str.strip()
        if not s.str.fullmatch(r"(?:0|[1-9]\d*)").fillna(False).all(): continue
        if s.str.len().max()>15: continue
        v=s.astype("int64").to_numpy()
        if v[0] in (0,1) and np.all(np.diff(v)==1): result.append(c)
    return result
