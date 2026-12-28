"""InsightX Pro — local analytical workbench."""

from __future__ import annotations
import io
import json
import os
import hashlib
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from insightx.data import Dataset, load, sources, demo, safe_csv, EXTENSIONS, identifier, check_frame, MAX_BYTES, spreadsheet_safe_frame
from insightx.cleaning import (
    quality,
    missing_audit,
    measures,
    text_columns,
    clean,
    TOKENS,
    integrity,
    protected,
)
from insightx.analytics import dates, group_summary, monthly, query, investigate, default_aggregation
from insightx.datesafe import parse_dates, year_fields
from insightx.prediction import train, forecast, segment, prepare_features
from insightx.ai import ask, DEFAULT_MODEL, ai_investigate, online_chat, available_models
from insightx.reporting import pdf_report, build_report, report_markdown, structured_pdf
from insightx.briefing import quality_conclusion, business_brief, recommend_fields
from insightx.advanced_agent import advanced_brief
from insightx.central import central_key, central_model
from insightx.workspace import pack, unpack
from insightx.intelligence import assess, automatic
from html import escape
from insightx.dashboard import PALETTES, theme_css, dashboard

st.set_page_config(page_title="InsightX Pro", page_icon="◈", layout="wide")
st.markdown(
    "<style>"
    + (Path(__file__).parent / ".streamlit" / "glass.css").read_text(encoding="utf-8")
    + "</style>",
    unsafe_allow_html=True,
)


def hero(title, body, tag):
    rings = "".join(f'<i style="--y:{i*9}px"></i>' for i in range(-4, 5))
    st.markdown(
        f'<div class="glasshero"><div class="rings">{rings}</div><small>{escape(tag)}</small><h1>{escape(title)}</h1><p>{escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def navigate(page):
    st.session_state.navigation = page


def shortcuts():
    for box, i, title, icon in zip(
        st.columns(3),
        [1, 2, 4],
        ["Import data", "Clean data", "Explore analytics"],
        ["upload_file", "auto_fix_high", "monitoring"],
    ):
        box.button(
            title,
            icon=f":material/{icon}:",
            on_click=navigate,
            args=(PAGES[i],),
            width="stretch",
            key=f"shortcut{i}",
        )


S = st.session_state
for k, v in {
    "datasets": {},
    "previews": {},
    "experiments": {},
    "agents": {},
    "chats": {},
    "reports": {},
    "export_checks": {},
    "experiment_settings": {},
    "agent_settings": {},
    "gemini_config": {"key":"","model":DEFAULT_MODEL,"consent":False},
}.items():
    if k not in S:
        S[k] = v
PAGES = [
    "Overview",
    "Data workspace",
    "Cleaning studio",
    "Data quality",
    "Analytics & BI",
    "Prediction lab",
    "AI chatbot",
    "AI BI agent",
    "Reports",
]
ICONS = [
    "space_dashboard",
    "database",
    "auto_fix_high",
    "verified",
    "monitoring",
    "model_training",
    "forum",
    "smart_toy",
    "description",
]
def activate_cleaned(page=None):
    S["data_view"] = "Current"
    if page is not None:
        navigate(page)

if "pending_data_view" in S:
    S["data_view"] = S.pop("pending_data_view")
if "next_dataset" in S:
    S.active_dataset = S.pop("next_dataset")
with st.sidebar:
    st.markdown(
        '<div class="brandx"><i><em></em><em></em><em></em></i><span>Insight<b>X</b> Pro</span></div>',
        unsafe_allow_html=True,
    )
    theme = st.selectbox("Color theme", list(PALETTES), key="palette")
    colors = PALETTES[theme]

    page = st.radio(
        "Workspace navigation",
        PAGES,
        format_func=lambda x: f":material/{ICONS[PAGES.index(x)]}: {x}",
        label_visibility="collapsed",
        key="navigation",
    )
    st.divider()
    if S.datasets:
        selected = st.selectbox(
            "Active dataset", list(S.datasets), key="active_dataset"
        )
        ds = S.datasets[selected]
        st.caption(
            f"{len(ds.current):,} rows · {ds.current.shape[1]} columns · revision {ds.version}"
        )
        view = st.radio("Data version", ["Current", "Raw"], horizontal=True, key="data_view")
        st.caption("Active: Raw data" if view == "Raw" or not ds.versions else "Active: Cleaned data")
        if ds.versions and view == "Raw":
            st.button("Use cleaned data",on_click=activate_cleaned,key="sidebar_cleaned",width="stretch")
    else:
        selected = None
        ds = None
        view = "Current"
    st.divider()
    st.caption(
        "Local-first · No data leaves your computer unless you enable Gemini planning."
    )
    if st.button("Load synthetic demo", width="stretch"):
        if "Demo sales (synthetic)" not in S.datasets and len(S.datasets) >= 6:
            st.warning("Session dataset limit reached.")
        else:
            if "Demo sales (synthetic)" not in S.datasets:
                S.datasets["Demo sales (synthetic)"] = demo()
            S.next_dataset = "Demo sales (synthetic)"
            st.rerun()

st.markdown(theme_css(theme), unsafe_allow_html=True)


def chart(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=15, r=15, t=20, b=15),
        colorway=colors,
    )
    for i, trace in enumerate(fig.data):
        if trace.type == "pie":
            trace.marker.colors = colors
        if trace.type in ("histogram", "bar", "box"):
            trace.marker.color = colors[(i+1)%len(colors)]
        if trace.type == "scatter":
            trace.line.color = colors[i%len(colors)]
            trace.marker.color = colors[i%len(colors)]
    fig.update_xaxes(
        gridcolor="rgba(90,89,145,0.14)", zerolinecolor="rgba(90,89,145,0.14)"
    )
    fig.update_yaxes(
        gridcolor="rgba(90,89,145,0.14)", zerolinecolor="rgba(90,89,145,0.14)"
    )
    fig.update_layout(hoverlabel=dict(bgcolor="#27314a",font_color="white"),font=dict(color="#435270"))
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo":False,"displayModeBar":True,"toImageButtonOptions":{"format":"png","scale":2}})


def kpis(df):
    q = quality(df)
    cols = st.columns(4)
    cols[0].metric(":material/table_rows: Records", f"{q['rows']:,}")
    cols[1].metric(":material/view_column: Fields", q["columns"])
    cols[2].metric(":material/verified: Quality score", f"{q['score']:.1f}/100")
    cols[3].metric(":material/search: Missing cells", f"{q['missing']:,}")
    return q


def require():
    if ds is None:
        st.info(
            "Open Data workspace to upload a file, or load the synthetic demo from the sidebar."
        )
        st.stop()
    return ds.raw if view == "Raw" else ds.current


def scope():
    return (selected, ds.version, view, ds.metadata["sha256"])


def invalidate_results():
    for bucket in ("experiments","agents","chats","reports","export_checks","experiment_settings","agent_settings"):
        for k in list(S[bucket]):
            if isinstance(k,tuple) and k[0]==selected:
                del S[bucket][k]

def error(e):
    st.error(str(e))


def table_download(df, label, key):
    st.download_button(
        label,
        safe_csv(df),
        file_name=key + ".csv",
        mime="text/csv",
        key="download_" + key,
    )


def output(result, key):
    if result.get("source"):
        st.caption(result["source"])
    st.markdown(str(result["summary"]),unsafe_allow_html=False)
    if "note" in result:
        st.caption(result["note"])
    if "table" in result:
        t = result["table"]
        st.dataframe(t, width="stretch", hide_index=True)
        if len(t) and len(t.columns) == 2:
            chart(
                px.line(t, x=t.columns[0], y=t.columns[1], markers=True)
                if t.columns[0] == "date"
                else px.bar(t, x=t.columns[0], y=t.columns[1])
            )
        table_download(t, "Export result", key)


if page == PAGES[0]:
    if ds is None:
        hero(
            "Explore your business data",
            "Import your own file or try the sample sales data. Your original stays available throughout the session.",
            "INSIGHTX   /   WORKSPACE",
        )
        a, b = st.columns(2)
        a.button(
            "Import a dataset",
            icon=":material/upload_file:",
            type="primary",
            width="stretch",
            on_click=navigate,
            args=(PAGES[1],),
        )
        if b.button(
            "Explore sample sales", icon=":material/monitoring:", width="stretch"
        ):
            S.datasets["Demo sales (synthetic)"] = demo()
            S.next_dataset = "Demo sales (synthetic)"
            st.rerun()
        st.subheader("Available tools")
        for box, name, desc in zip(
            st.columns(3),
            ["Cleaning studio", "Analytics & BI", "Prediction lab"],
            [
                "Preview automatic fixes or choose each cleaning rule yourself.",
                "Compare segments and track how key measures change over time.",
                "Compare models and check performance on held-out data.",
            ],
        ):
            box.markdown(
                f'<div class="quickglass"><strong>{name}</strong><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )
        st.stop()
    hero(
        "Dataset overview",
        f"{selected}  ·  {view} data  ·  Revision {ds.version}",
        "INSIGHTX   /   WORKSPACE",
    )
    shortcuts()
    df = require()
    q = kpis(df)
    a, b = st.columns([1.5, 1])
    with a:
        st.subheader("Dataset preview")
        st.dataframe(df.head(12), width="stretch", hide_index=True)
    with b:
        st.subheader("Data health")
        st.progress(q["score"] / 100, text=q["rating"])
        st.metric("Completeness", f"{q['completeness']:.2f}%")
        st.metric("Duplicate-free", f"{q['duplicate_free']:.2f}%")
        st.caption(
            "Open Data quality to see the six checks and which ones apply to this dataset."
        )
    n = measures(df)
    dt = dates(df)
    if n and dt:
        st.subheader("Monthly trend")
        a, b = st.columns(2)
        val = a.selectbox("Measure", n)
        date = b.selectbox("Date", dt)
        try:
            trend = monthly(df, date, val)
            chart(px.line(trend, x="date", y="value", markers=True))
        except Exception as e:
            error(e)

elif page == PAGES[1]:
    st.title("Data workspace")
    st.caption("Import multiple files, inspect schema and combine datasets.")
    files = st.file_uploader(
        "Drop business files here",
        type=EXTENSIONS,
        accept_multiple_files=True,
        help="50 MB/file · CSV, TSV, TXT, Excel, JSON, JSONL, Parquet, SQLite",
    )
    if files:
        for i, f in enumerate(files):
            with st.container(border=True):
                st.write(f"**{f.name}** · {f.size/1024:.1f} KB")
                raw = f.getvalue()
                try:
                    choices = sources(f.name, raw)
                    if not choices:
                        raise ValueError("No sheets or tables.")
                    source = (
                        st.selectbox("Sheet / table", choices, key=f"source_{i}")
                        if choices != [None]
                        else None
                    )
                    if st.button("Import dataset", key=f"import_{i}"):
                        df, meta = load(f.name, raw, source)
                        name = f.name + (f" · {source}" if source is not None else "")
                        if name in S.datasets:
                            name += f" ({meta['sha256'][:8]})"
                        if name in S.datasets:
                            st.warning(
                                "Dataset already imported; choose it in the sidebar."
                            )
                        elif len(S.datasets) >= 6:
                            st.warning(
                                "Maximum six session datasets; remove one before importing."
                            )
                        else:
                            S.datasets[name] = Dataset(name, raw, df, meta)
                            S.next_dataset = name
                            st.rerun()
                except Exception as e:
                    error(e)
    if ds:
        df = require()
        kpis(df)
        with st.expander("File metadata & schema"):
            st.json(ds.metadata)
            st.dataframe(missing_audit(df), hide_index=True, width="stretch")
        st.dataframe(df.head(100), width="stretch", hide_index=True)
        a, b, c = st.columns(3)
        a.download_button(
            "Download original bytes",
            ds.raw_bytes,
            file_name=ds.metadata["file"],
            key="original",
        )
        b.download_button(
            "Export current CSV",
            safe_csv(ds.current),
            "insightx_current.csv",
            "text/csv",
        )
        if c.button("Remove active dataset"):
            del S.datasets[selected]
            for bucket in (
                "previews",
                "experiments",
                "agents",
                "chats",
                "reports",
                "export_checks",
                "experiment_settings",
                "agent_settings",
            ):
                for key in list(S[bucket]):
                    if key == selected or (
                        isinstance(key, tuple) and key[0] == selected
                    ):
                        del S[bucket][key]
            st.rerun()
    st.subheader("Save or restore a dataset workspace")
    st.caption(
        "Download a portable snapshot containing original bytes, raw data, retained cleaned versions and their logs. Restore it in a new session. Snapshots contain your data; keep them private."
    )
    if ds:
        if st.button("Prepare workspace snapshot"):
            try:
                snapshot = pack(ds)
                if len(snapshot) > 50 * 1024**2:
                    raise ValueError(
                        "Snapshot too large to restore via the 50 MB uploader; export current data instead."
                    )
                S.export_checks[scope()] = snapshot
            except Exception as e:
                error(e)
        if scope() in S.export_checks:
            st.download_button(
                "Download workspace snapshot",
                S.export_checks[scope()],
                "insightx_workspace.zip",
                "application/zip",
            )
    restore = st.file_uploader(
        "Restore InsightX workspace ZIP", type=["zip"], key="restore_snapshot"
    )
    if restore is not None and st.button("Restore snapshot"):
        try:
            item = unpack(restore.getvalue())
            if len(S.datasets) >= 6:
                raise ValueError("Session dataset limit reached.")
            name = item.name
            if name in S.datasets:
                name += " (restored)"
            if name in S.datasets:
                raise ValueError("A restored copy already exists.")
            item.name = name
            S.datasets[name] = item
            S.next_dataset = name
            st.rerun()
        except Exception as e:
            error(e)
    if len(S.datasets) > 1:
        st.subheader("Combine two datasets")
        left = st.selectbox("Left dataset", list(S.datasets))
        right = st.selectbox("Right dataset", [x for x in S.datasets if x != left])
        x, y = S.datasets[left].current, S.datasets[right].current
        op = st.radio("Operation", ["Append rows", "Join by key"], horizontal=True)
        if op == "Join by key":
            a, b, c = st.columns(3)
            lk = a.selectbox("Left key", list(x))
            rk = b.selectbox("Right key", list(y))
            how = c.selectbox("Join type", ["left", "inner", "outer"])
            validate = st.selectbox(
                "Allowed key relationship", ["one_to_one", "many_to_one", "one_to_many"]
            )
        name = st.text_input("New dataset name", "Combined data")
        if st.button("Create combined dataset"):
            try:
                if name in S.datasets or not name.strip():
                    raise ValueError("Choose a new unique name.")
                if len(S.datasets) >= 6:
                    raise ValueError("Session dataset limit reached.")
                if op == "Append rows":
                    if set(x) != set(y):
                        raise ValueError("Append requires the same column names.")
                    z = pd.concat([x, y], ignore_index=True)
                else:
                    if (
                        x[lk].isna().any()
                        or y[rk].isna().any()
                        or x[lk].astype("string").str.strip().eq("").any()
                        or y[rk].astype("string").str.strip().eq("").any()
                        or x[lk].astype("string").str.strip().str.lower().isin(TOKENS).any()
                        or y[rk].astype("string").str.strip().str.lower().isin(TOKENS).any()
                    ):
                        raise ValueError("Resolve missing join keys first.")
                    z = x.merge(
                        y,
                        left_on=lk,
                        right_on=rk,
                        how=how,
                        validate=validate,
                        suffixes=("_left", "_right"),
                    )
                # retain generated dataset as a new immutable source
                if not z.columns.is_unique: raise ValueError("Combined headers collide. Rename source fields first.")
                frame = check_frame(z.reset_index(drop=True))
                raw = frame.to_csv(index=False).encode("utf-8")
                if len(raw)>MAX_BYTES: raise ValueError("Combined CSV exceeds the 50 MB restore limit.")
                meta={"file":name+".csv","format":"csv","source":None,"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),"encoding":"utf-8","delimiter":","}
                meta["lineage"] = {
                    "left": left,
                    "left_revision": S.datasets[left].version,
                    "right": right,
                    "right_revision": S.datasets[right].version,
                    "operation": op,
                }
                S.datasets[name] = Dataset(name, raw, frame, meta)
                S.next_dataset = name
                st.success("Combined dataset created.")
                st.rerun()
            except Exception as e:
                error(e)

elif page == PAGES[2]:
    st.title("Cleaning studio")
    require()
    df = ds.current
    q = kpis(df)
    if view == "Raw":
        st.info(
            "Cleaning uses the current revision. The original remains available under Raw."
        )
    mode = st.radio(
        "Cleaning mode",
        ["Automatic", "Manual"],
        horizontal=True,
        key="mode",
        label_visibility="collapsed",
        format_func=lambda v: (
            ":material/auto_awesome: Automatic"
            if v == "Automatic"
            else ":material/tune: Manual"
        ),
    )
    if mode == "Automatic":
        with st.container(border=True, key="auto_panel"):
            st.subheader("Automatic cleaning")
            st.write(
                "Convert Indian currency, number formats and compatible units automatically; detect exported indexes, standardize categories and flag unusual values. Ambiguous columns stay unchanged for review."
            )
            a, b, c = st.columns(3)
            options = {
                "mode": mode,
                "dedup": a.checkbox("Remove exact duplicates", value=True),
                "tokens": b.checkbox(
                    "Treat NA, N/A, - and similar tokens as missing", value=True
                ),
                "fill": c.checkbox(
                    "Estimate missing values",
                    help="Use medians for recognized measures and Unknown for recognized categories. This changes the distribution.",
                ),
            }
            options["drop_index"] = st.checkbox("Remove confirmed exported row index", value=True, help="Only an index-like header with a complete 0/1-based consecutive sequence qualifies. Raw data stays intact.")
            st.caption("INR values become rupees; km, kg, cc, seats and percentages become numeric base units (percentages as fractions). Mixed currencies, ambiguous units and IDs are protected. Outliers are reported after conversion, not removed.")
    else:
        st.caption("Choose each transformation and check its effect before committing.")
        textcols = [c for c in text_columns(df) if not protected(df, c)]
        options = {"mode": mode}
        with st.expander("1–4 · Backup, schema and missing values", expanded=True):
            if st.toggle("Show column audit"):
                st.dataframe(missing_audit(df), width="stretch", hide_index=True)
            options["auto_infer"] = st.checkbox(
                "Infer unambiguous numeric, ISO date and Boolean types", value=True
            )
            options["normalize"] = st.checkbox(
                "Normalize blank strings and selected missing tokens", value=True
            )
            options["tokens"] = [
                x.strip()
                for x in st.text_input(
                    "Missing tokens (comma-separated)", ", ".join(TOKENS)
                ).split(",")
                if x.strip()
            ]
            a, b = st.columns(2)
            options["numeric_fill"] = a.selectbox(
                "Numeric null treatment", ["None", "Median", "Mean", "Mode", "Zero"]
            )
            options["text_fill"] = b.selectbox(
                "Text null treatment", ["None", "Mode", "Unknown"]
            )
        with st.expander("5 · Safe parsing & units"):
            numcols = st.multiselect(
                "Convert text to numeric (protected IDs excluded)", textcols
            )
            options["numeric_parse"] = {
                c: st.selectbox(
                    f"Unit in {c}",
                    ["Plain", "INR", "USD", "EUR", "GBP", "%", "lakh", "crore", "km", "kg", "cc", "seats"],
                    key="unit_" + c,
                )
                for c in numcols
            }
            dcols = st.multiselect(
                "Convert to datetime", [c for c in textcols if c not in numcols]
            )
            options["date_parse"] = {
                c: st.text_input(f"Date format for {c}", "%Y-%m-%d", key="fmt_" + c)
                for c in dcols
            }
            options["bool_parse"] = st.multiselect(
                "Convert true/false, yes/no, 1/0 to Boolean",
                [c for c in textcols if c not in numcols + dcols],
            )
            options["coerce_failures"] = st.checkbox(
                "Allow failed parses to become null (otherwise skip column)"
            )
            st.caption(
                "Percentages become fractions; lakh/crore become base units. Bare values use your selected unit; incompatible labels are skipped unless you explicitly allow failed values to become null."
            )
        with st.expander("6–7 · Text standardization and duplicates"):
            options["trim"] = st.multiselect(
                "Text columns to standardize",
                [
                    c
                    for c in textcols
                    if c not in numcols + dcols + options["bool_parse"]
                ],
            )
            options["case"] = st.radio(
                "Case handling", ["Trim", "Lower", "Upper"], horizontal=True
            )
            options["exact_duplicates"] = st.checkbox("Remove exact duplicate rows")
            options["key_duplicates"] = st.multiselect(
                "Remove repeated non-null key combinations (keep first; use only if truly unique)",
                list(df),
            )
        with st.expander("8 · Outlier detection and treatment"):
            options["outlier_cols"] = st.multiselect(
                "Measure columns to inspect",
                list(dict.fromkeys(measures(df) + numcols)),
            )
            options["outlier_method"] = st.radio(
                "Method", ["IQR", "Z-score", "Domain"], horizontal=True
            )
            options["multiplier"] = st.slider(
                "IQR multiplier / Z threshold", 1.0, 5.0, 1.5, 0.5
            )
            options["outlier_action"] = st.radio(
                "Action", ["Report", "Flag", "Cap", "Remove"], horizontal=True
            )
            options["bounds"] = {}
            if options["outlier_method"] == "Domain":
                for c in options["outlier_cols"]:
                    a, b = st.columns(2)
                    lo = a.number_input(f"{c} minimum", value=0.0, key="lo_" + c)
                    hi = b.number_input(f"{c} maximum", value=1000000.0, key="hi_" + c)
                    options["bounds"][c] = (lo, hi)
        with st.expander("9 · Integrity checks"):
            options["integrity_keys"] = st.multiselect(
                "Required unique key columns", list(df)
            )
            if st.checkbox("Check chronological consistency") and len(df.columns) > 1:
                a, b = st.columns(2)
                first = a.selectbox("Start date", list(df))
                last = b.selectbox("End date", [c for c in df if c != first])
                options["date_pair"] = (first, last)
    st.caption("Preview first. Your data changes only after you commit.")
    if st.button("Run cleaning preview", type="primary"):
        try:
            S.previews.pop(selected, None)
            with st.spinner("Checking data and preparing changes…"):
                result, log, checks = (
                    automatic(df, options)
                    if mode == "Automatic"
                    else clean(df, options)
                )
                log.sort(key=lambda item: int(item["step"].split(".")[0]))
            if result.empty:
                raise ValueError("Cleaning would remove every row. Change options.")
            S.previews[selected] = (ds.version, result, log, checks, options.copy())
        except Exception as e:
            error(e)
    p = S.previews.get(selected)
    if p and p[0] == ds.version and p[4]["mode"] == mode:
        _, result, log, checks, preview_options = p
        if preview_options != options:
            st.warning(
                "Options changed after preview. The displayed preview uses previous settings; rerun before committing."
            )
        before = quality(df)
        after = quality(result)
        cols = st.columns(4)
        for box, key, title in zip(
            cols,
            ["rows", "missing", "duplicates", "score"],
            ["Rows", "Missing cells", "Duplicates", "Quality score"],
        ):
            box.metric(title, after[key], round(after[key] - before[key], 2))
        st.dataframe(pd.DataFrame(log), width="stretch", hide_index=True)
        table_download(pd.DataFrame(log), "Download cleaning log", "cleaning_log")
        if checks:
            st.subheader("Items for review")
        if checks:
            st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.write("Current preview")
        a.dataframe(df.head(20))
        b.write("Proposed result")
        b.dataframe(result.head(20))
        if st.button("Discard preview"):
            S.previews.pop(selected, None)
            st.rerun()
        if st.button(
            "Commit reviewed changes",
            disabled=preview_options != options,
            type="primary",
        ):
            ds.commit(result, log)
            S["pending_data_view"]="Current"
            invalidate_results()
            S.previews.pop(selected, None)
            st.rerun()
    if ds.versions:
        st.success("Cleaned revision is ready for analysis. The original data is preserved.")
        nav1, nav2, nav3 = st.columns(3)
        nav1.button("Use Cleaned Data", on_click=activate_cleaned, width="stretch")
        nav2.button("Continue to Analytics", on_click=activate_cleaned, args=(PAGES[4],), width="stretch")
        nav3.button("Analyze with AI BI Agent", on_click=activate_cleaned, args=(PAGES[7],), width="stretch")
        a, b, c = st.columns(3)
        if a.button("Undo last commit", disabled=not ds.versions):
            ds.undo()
            invalidate_results()
            S.previews.pop(selected,None)
            st.rerun()
        if b.button("Restore untouched raw", disabled=not ds.versions):
            ds.reset()
            invalidate_results()
            S.previews.pop(selected,None)
            st.rerun()
        c.download_button(
            "Export current cleaned CSV",
            safe_csv(ds.current),
            "insightx_cleaned.csv",
            "text/csv",
        )
        if st.button("Verify CSV export round-trip"):
            try:
                exported = safe_csv(ds.current)
                loaded = pd.read_csv(
                    io.BytesIO(exported), dtype="string", keep_default_na=False
                )
                ok = loaded.shape == ds.current.shape and list(loaded) == list(
                    ds.current
                )
                st.write(
                    "Shape and columns verified."
                    if ok
                    else "Round-trip shape/header mismatch. Review export."
                )
            except Exception as e:
                error(e)
        st.caption(
            "Keep up to three cleaned checkpoints per dataset during this session. Export your work before closing."
        )
    if ds.versions:
        with st.expander("Committed cleaning audit"):
            st.dataframe(pd.DataFrame(ds.versions[-1][1]), hide_index=True)

elif page == PAGES[3]:
    st.title("Data quality")
    df = require()
    q = kpis(df)
    a, b = st.columns(2)
    a.metric("Completeness", f"{q['completeness']:.2f}%")
    b.metric("Duplicate-free", f"{q['duplicate_free']:.2f}%")
    st.subheader("Quality breakdown")
    _, breakdown, issues = assess(df)
    st.dataframe(breakdown, hide_index=True, width="stretch")
    st.caption(
        "Only applicable checks contribute to the weighted score. Numeric text, invalid values, incompatible units and probable exported indexes are assessed. A blank score means not assessed; 100 is not proof of factual accuracy. Date checks accept ISO and unambiguous slash dates; use Manual for ambiguous dates. Ratings assume 1–5, ages 1–120. Example indices start at zero."
    )
    if not issues.empty:
        st.subheader("Issues to review")
        st.dataframe(issues, width="stretch", hide_index=True)
        table_download(issues, "Export issues", "quality_issues")
    st.subheader("Column profile")
    audit = missing_audit(df)
    st.dataframe(audit, width="stretch", hide_index=True)
    audit["potential_missing"] = audit.nulls + audit.blanks + audit.tokens
    if audit.potential_missing.sum():
        chart(
            px.bar(
                audit.sort_values("potential_missing", ascending=False).head(30),
                x="column",
                y="potential_missing",
            )
        )
    st.subheader("Raw vs current")
    st.dataframe(
        pd.DataFrame([quality(ds.raw), quality(ds.current)], index=["Raw", "Current"]),
        width="stretch",
    )
    table_download(audit, "Export quality audit", "quality_audit")
    with st.container(border=True):
        st.subheader(":material/assignment_turned_in: Quality conclusion")
        conclusion=quality_conclusion(df,ds.raw,q,(q["score"],breakdown,issues))
        st.markdown("**"+conclusion["headline"]+"**")
        for detail in conclusion["details"]: st.write(detail)
        st.markdown("**Recommended next steps**")
        for action in conclusion["actions"]: st.write("• "+action)
        st.caption(conclusion["limitation"])

elif page == PAGES[4]:
    st.title("Analytics & BI")
    df = require()
    with st.expander("Dashboard filters"):
        dim = st.selectbox(
            "Filter field", ["(None)"] + [c for c in df if 1 <= df[c].nunique() <= 100]
        )
        if dim != "(None)":
            values = sorted(df[dim].dropna().astype(str).unique().tolist())
            selected_values = st.multiselect("Include values", values, default=values)
            df = df.loc[df[dim].astype(str).isin(selected_values)]
        dts = dates(df)
        if dts and st.checkbox("Filter by date range"):
            datefield = st.selectbox("Date field", dts)
            d = parse_dates(df[datefield])
            if d.notna().any():
                span = st.date_input("Period", (d.min().date(), d.max().date()))
                if len(span) == 2:
                    df = df.loc[d.dt.date.between(span[0], span[1])]
    if df.empty:
        st.warning("No matching rows.")
        st.stop()
    dashboard(df, colors)
    if not st.toggle("Show advanced analysis", key="more_charts"):
        st.stop()
    nums = measures(df)
    dims = [c for c in df if (c not in nums or c in year_fields(df)) and not protected(df,c)] or list(df)
    advanced=st.radio("Choose advanced view",["Business KPIs","Distributions","Relationships","Trend"],horizontal=True)
    if advanced=="Business KPIs":
        a, b, c = st.columns(3)
        group = a.selectbox("Group by", dims)
        agg = b.selectbox(
            "Aggregation",
            ["sum", "mean", "median", "min", "max", "count"] if nums else ["count"],
        )
        val = c.selectbox("Measure", nums) if nums else None
        if agg != "count":
            series = df[val]
            total = series.sum(min_count=1) if agg=="sum" else getattr(series,agg)()
            st.metric(
                f"{agg.title()} {val}", f"{total:,.2f}" if pd.notna(total) else "No values"
            )
        t = group_summary(df, group, val, agg)
        chart(
            px.bar(t.head(15), x="result", y=t.columns[0], orientation="h").update_yaxes(
                autorange="reversed"
            )
        )
        st.dataframe(t.head(100), hide_index=True)
        table_download(t, "Export grouped KPIs", "grouped_kpis")
    if advanced=="Distributions":
        if nums:
            val = st.selectbox("Distribution measure", nums)
            sample = df.sample(min(len(df), 20000), random_state=42)
            chart(px.histogram(sample, x=val, nbins=40))
            chart(px.box(sample, y=val))
            st.caption("Distribution charts use at most 20,000 sampled rows.")
            st.dataframe(df[nums].describe().T, width="stretch")
        else:
            st.info("No numeric measures; parse selected columns in Cleaning studio.")
        group = st.selectbox("Category distribution", dims)
        t = group_summary(df, group, agg="count").head(12)
        chart(px.pie(t, names=t.columns[0], values="result", hole=0.64))
        st.caption(
            "Top 12 categories only; share denominator is the displayed categories."
        )
    if advanced=="Relationships":
        if len(nums) > 1:
            x, y = st.columns(2)
            xc = x.selectbox("X axis", nums)
            yc = y.selectbox("Y axis", nums, index=1)
            sample = df.sample(min(len(df), 10000), random_state=42)
            chart(px.scatter(sample, x=xc, y=yc, opacity=0.55))
            corr = df[nums[:30]].corr()
            chart(
                px.imshow(
                    corr,
                    zmin=-1,
                    zmax=1,
                    color_continuous_scale="RdBu",
                    text_auto=".2f",
                    aspect="auto",
                )
            )
            st.caption(
                "Scatter sampled up to 10,000 rows. Correlation (first 30 measures) is not causation."
            )
        else:
            st.info("At least two numeric measures are required.")
    if advanced=="Trend":
        dts = dates(df)
        if dts:
            a, b = st.columns(2)
            date = a.selectbox("Date column", dts)
            metric = b.selectbox("Metric", ["(Row count)"] + nums)
            try:
                trend_agg=st.selectbox("Trend aggregation",["sum","mean","median","min","max"],index=["sum","mean","median","min","max"].index(default_aggregation(metric)),key="advanced_trend_agg") if metric!="(Row count)" else "sum"
                t = monthly(df, date, None if metric == "(Row count)" else metric, agg=trend_agg)
                chart(px.line(t, x="date", y="value", markers=True))
                st.dataframe(t, hide_index=True)
                table_download(t, "Export trend", "monthly_trend")
            except Exception as e:
                error(e)
        else:
            st.info("Choose and parse a date column in the cleaning studio.")
elif page == PAGES[5]:
    st.title("Prediction lab")
    df = require()
    nums = measures(df)
    task = st.radio(
        "Model task",
        ["Regression", "Classification", "Monthly forecasting", "Segmentation"],
        horizontal=True,
    )
    st.caption(
        "Experiments use selected data only. Remove target-derived fields, IDs and future information. Holdout scores are exploratory, not deployment guarantees."
    )
    if task in ("Regression", "Classification"):
        candidates = (
            nums
            if task == "Regression"
            else [c for c in df if not protected(df,c) and 2 <= df[c].nunique() <= 30]
        )
        if not candidates:
            st.info("No suitable target columns.")
            st.stop()
        target = st.selectbox("Target to predict", candidates)
        available = [
            c
            for c in df
            if c != target
            and not protected(df,c)
            and c not in dates(df)
            and (c in nums or df[c].nunique() <= 100)
            and not c.startswith("_insightx_")
        ]
        suggested=[c for c in available if not any(token in c.lower() for token in ("revenue","profit","total","target","outcome","label","prediction"))][:6]
        features = st.multiselect("Input features (review leakage)", available,default=suggested,key="features_"+target+"_"+task)
        with st.expander("Advanced model settings"):
            test_size = st.slider("Holdout fraction", 0.2, 0.4, 0.25, 0.05)
        st.caption("Suggested features are a starting point. Remove any derived-from-target or future information before training.")
        settings=(task,target,tuple(features),test_size)
        if st.button("Train & compare models", type="primary"):
            S.experiments.pop(scope(),None)
            S.reports.pop(scope(),None)
            S.experiment_settings[scope()]=settings
            try:
                with st.spinner("Training candidate models..."):
                    S.experiments[scope()] = (
                        "supervised",
                        train(df, target, features, task, test_size),
                        target,
                    )
            except Exception as e:
                error(e)
        record = S.experiments.get(scope())
        if record and record[0] == "supervised" and S.experiment_settings.get(scope())!=settings:
            st.info("Settings changed. Train again to see results for the current selection.")
        if record and record[0] == "supervised" and S.experiment_settings.get(scope())==settings:
            _, r, trained_target = record
            st.subheader(f"Experiment: {trained_target} · {r['task']}")
            st.caption(
                f"Features: {', '.join(r['features'])} · Train {r['training']:,} · Holdout {r['testing']:,} · {r['split_method']}"
            )
            best=r["scores"].loc[r["scores"].model.eq(r["best"])].iloc[0]
            cards=st.columns(3)
            cards[0].metric("Best model",r["best"])
            if "confusion" in r:
                cards[1].metric("Accuracy",f"{best['Accuracy']:.1%}")
                cards[2].metric("Macro F1",f"{best['Macro F1']:.3f}")
                score_label="Macro F1"
            else:
                cards[1].metric("Mean absolute error",f"{best['MAE']:,.2f}")
                cards[2].metric("R²",f"{best['R2']:.3f}")
                score_label="MAE"
            a,b=st.columns([1.15,1])
            with a:
                st.markdown("**Model comparison**")
                fig=px.bar(r["scores"],x=score_label,y="model",orientation="h",text_auto=".3g")
                fig.update_yaxes(autorange="reversed")
                chart(fig)
                st.caption("Lower MAE is better." if score_label=="MAE" else "Higher Macro F1 is better.")
            with b:
                if "confusion" in r:
                    st.markdown("**Actual vs predicted classes**")
                    chart(px.imshow(r["confusion"],text_auto=True,color_continuous_scale=["#F0EBFC",colors[0]],labels=dict(x="Predicted",y="Actual",color="Count"),aspect="auto"))
                else:
                    st.markdown("**Actual vs predicted**")
                    p=r["predictions"].sample(min(3000,len(r["predictions"])),random_state=42)
                    fig=px.scatter(p,x="actual",y="predicted",opacity=.48)
                    lo=float(min(p.actual.min(),p.predicted.min())); hi=float(max(p.actual.max(),p.predicted.max()))
                    fig.add_shape(type="line",x0=lo,y0=lo,x1=hi,y1=hi,line=dict(color="#8792a5",dash="dash"))
                    chart(fig)
                    st.caption("Closer points to the diagonal indicate smaller prediction errors.")
            with st.expander("Detailed metrics and feature importance"):
                st.dataframe(r["scores"],hide_index=True,width="stretch")
                chart(px.bar(r["importance"],x="importance",y="feature",orientation="h").update_yaxes(autorange="reversed"))
                if "confusion" not in r:
                    residual=r["predictions"].assign(error=lambda x:x.actual-x.predicted)
                    chart(px.histogram(residual,x="error",nbins=35,title="Prediction error distribution"))
            st.caption(
                "Permutation importance on the holdout. Negative values can occur."
            )
            table_download(
                r["predictions"], "Download holdout predictions", "holdout_predictions"
            )
            st.subheader("Predict a new record")
            sample = df[r["features"]].head(1).copy()
            sample = st.data_editor(
                sample,
                hide_index=True,
                key="new_record_" + hashlib.sha256(repr((scope(),settings)).encode()).hexdigest()[:16],
            )
            if st.button("Predict record"):
                try:
                    st.metric(
                        "Predicted " + trained_target,
                        str(
                            r["model"].predict(prepare_features(sample, r["features"]))[
                                0
                            ]
                        ),
                    )
                except Exception as e:
                    error(e)
    elif task == "Monthly forecasting":
        if not dates(df) or not nums:
            st.info("Need a date and numeric measure.")
            st.stop()
        a, b = st.columns(2)
        d = a.selectbox("Date", dates(df))
        v = b.selectbox("Measure", nums)
        h = st.slider("Forecast months", 1, 12, 6)
        agg=st.selectbox("Forecast aggregation",["sum","mean"],index=0 if default_aggregation(v)=="sum" else 1)
        settings=(task,d,v,h,agg)
        if st.button("Compare forecast models", type="primary"):
            S.experiments.pop(scope(),None)
            S.reports.pop(scope(),None)
            S.experiment_settings[scope()]=settings
            try:
                S.experiments[scope()] = ("forecast", forecast(df, d, v, h,agg), v)
            except Exception as e:
                error(e)
        record = S.experiments.get(scope())
        if record and record[0]=="forecast" and S.experiment_settings.get(scope())!=settings:
            st.info("Settings changed. Compare forecast models again.")
        if record and record[0] == "forecast" and S.experiment_settings.get(scope())==settings:
            _, r, v = record
            st.subheader(f"{v} forecast · {r['best']}")
            a,b,c=st.columns(3)
            a.metric("Best model",r["best"])
            b.metric("Holdout MAE",f"{r['scores'].iloc[0]['MAE']:,.2f}")
            c.metric("Next month forecast",f"{r['forecast'].forecast.iloc[0]:,.2f}")
            history = r["history"]
            future=r["forecast"]
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=history.date,y=history.value,name="Actual",mode="lines+markers",line=dict(width=3)))
            fig.add_trace(go.Scatter(x=pd.concat([history.date.tail(1),future.date]),y=pd.concat([history.value.tail(1),future.forecast]),name="Forecast",mode="lines+markers",line=dict(dash="dash",width=3)))
            chart(fig)
            st.dataframe(future,hide_index=True)
            with st.expander("Model metrics and chronological holdout"):
                st.dataframe(r["scores"],hide_index=True)
                st.dataframe(r["holdout"],hide_index=True)
            table_download(r["forecast"], "Export forecast", "forecast")
            st.caption(
                "Simple trend/naive baselines, no calibrated prediction interval. Verify seasonality and coverage; boundary months excluded."
            )
    else:
        features = st.multiselect("Numeric segmentation features", nums,default=nums[:3])
        k = st.slider("Number of clusters", 2, 8, 3)
        settings=(task,tuple(features),k)
        if st.button("Fit K-means", type="primary"):
            S.experiments.pop(scope(),None)
            S.reports.pop(scope(),None)
            S.experiment_settings[scope()]=settings
            try:
                S.experiments[scope()] = (
                    "segment",
                    segment(df, features, k),
                    "K-means",
                )
            except Exception as e:
                error(e)
        record = S.experiments.get(scope())
        if record and record[0]=="segment" and S.experiment_settings.get(scope())!=settings:
            st.info("Settings changed. Fit K-means again.")
        if record and record[0] == "segment" and S.experiment_settings.get(scope())==settings:
            data, centers, label = record[1]
            c1,c2=st.columns(2)
            c1.metric("Clusters",len(centers));c2.metric("Records segmented",f"{len(data):,}")
            counts=data[label].value_counts().sort_index().rename("records").reset_index()
            chart(px.bar(counts,x=label,y="records",text_auto=True,title="Cluster sizes"))
            if len(features)>=2:
                sample=data.sample(min(5000,len(data)),random_state=42).copy()
                sample[label]=sample[label].astype(str)
                chart(px.scatter(sample,x=features[0],y=features[1],color=label,color_discrete_sequence=colors,opacity=.65,title="Cluster view"))
            st.dataframe(centers,width="stretch")
            table_download(data, "Export segmented dataset", "segmented")

elif page == PAGES[6]:
    st.title("AI data chatbot")
    df=(ds.raw if view=="Raw" else ds.current) if ds else pd.DataFrame()
    chat_scope=scope() if ds else ("general_chat",0,"No dataset","")
    cfg=S.gemini_config
    shared=central_key()
    mode=st.radio("Chat mode",["Offline (supported analytical questions)","Gemini online chat"],index=1 if shared or cfg.get("key") else 0,horizontal=True)
    enabled=mode.startswith("Gemini")
    key=shared or cfg.get("key","")
    model=central_model() if shared else cfg.get("model",DEFAULT_MODEL)
    consent=cfg.get("consent",False)
    if enabled:
        with st.expander("Gemini API connection",expanded=not bool(key and consent)):
            if shared:
                st.success("Server-managed Gemini connection • no personal key needed")
                st.caption(f"Configured model: {model}. Shared request limits apply.")
            else:
                key=st.text_input("Gemini API key",type="password",value=key,key="online_api_key").strip()
            if not shared and cfg.get("key")!=key:
                cfg.pop("models",None)
                cfg["consent"]=False
            if not shared: cfg["key"]=key
            if st.button("Check API connection",disabled=not key):
                try:
                    cfg["models"]=available_models(key)
                    st.success(f"Connection successful. {len(cfg['models'])} Gemini text-capable models listed.")
                except Exception as e: error(e)
            choices=cfg.get("models",[])
            if shared:
                pass
            elif choices:
                model=st.selectbox("Model",choices,index=choices.index(model) if model in choices else 0)
            else:
                model=st.text_input("Model ID",value=model,key="online_model_id")
            if not shared: cfg["model"]=model.strip()
            consent=st.checkbox("Allow sending questions, recent conversation plans and dataset schema to Gemini. No raw dataset rows or calculated results are sent.",value=cfg.get("consent",False),key="online_consent")
            cfg["consent"]=consent
            st.caption("Key stays in this session, not in the project ZIP or exported workspace. Provider quota and charges apply.")
        if key and consent:
            st.success("Online chat ready • ask directly below.")
        else:
            st.info("Enter your API key and enable the permission once to start.")
    else:
        st.caption("Offline questions are calculated locally. Try 'how many rows', 'average car_prices_in_rupee' or 'count rows by fuel_type'.")
    if ds:
        st.caption(f"Dataset: {selected} · {len(df):,} rows · {view} view")
    else:
        st.caption("No dataset selected. Online chat can answer general questions; upload a dataset for calculations.")
    history=S.chats.setdefault(chat_scope,[])
    if not history:
        with st.chat_message("assistant"):
            st.write("Hi! I’m InsightX. Ask about your data, compare groups, or ask for help interpreting results." if ds else "Hi! I’m InsightX. Connect Gemini to start a general conversation.")
    for i,(question,plan,result) in enumerate(history):
        with st.chat_message("user"): st.write(question)
        with st.chat_message("assistant"):
            output(result,f"chat_{i}")
            if plan and plan.get("op"):
                with st.expander("See calculation plan"): st.json(plan)
    question=st.chat_input("Ask InsightX anything about your data",disabled=(enabled and not(key and consent)) or (not enabled and ds is None))
    if question:
        try:
            with st.spinner("InsightX is thinking..."):
                plan,result=online_chat(df,question,key,model,history) if enabled else ask(df,question)
            history.append((question,plan,result))
            history[:]=history[-12:]
            st.rerun()
        except Exception as e: error(e)
    if history and st.button("Clear conversation"):
        history.clear();st.rerun()
    if ds is None: st.stop()
    with st.expander("Structured query builder (exact, no AI needed)"):
        op = st.selectbox(
            "Operation",
            [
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
            ],
        )
        p = {"op": op}
        if op=="missing":
            p["column"]=st.selectbox("Check missing in",[None]+list(df),format_func=lambda v:"All columns" if v is None else v)
        elif op in ("sum", "mean", "median", "min", "max"):
            p["column"] = st.selectbox("Numeric column", measures(df) or [None])
        elif op in ("nunique", "count"):
            p["column"] = st.selectbox("Column", list(df))
        elif op == "group":
            p["group"] = st.selectbox("Group", list(df))
            p["agg"] = st.selectbox(
                "Aggregate", ["count", "sum", "mean", "median", "min", "max", "nunique"]
            )
            p["column"] = None if p["agg"]=="count" else st.selectbox("Value", list(df) if p["agg"]=="nunique" else measures(df) or [None])
        elif op == "trend":
            p["group"] = st.selectbox("Date", dates(df) or [None])
            p["column"] = st.selectbox("Metric", [None] + measures(df))
        if st.checkbox("Add filter"):
            col = st.selectbox("Filter column", list(df))
            kind = st.selectbox("Operator", ["eq", "year", "gt", "lt", "ge", "le"])
            value = st.text_input("Value")
            p["filters"] = [{"column": col, "op": kind, "value": value}]
        if st.button("Run query"):
            try:
                S["builder_result"]=(scope(),p.copy(),query(df,p))
            except Exception as e:
                S.pop("builder_result",None)
                error(e)
        stored=S.get("builder_result")
        if stored and stored[0]==scope() and stored[1]==p:
            output(stored[2],"builder")

elif page == PAGES[7]:
    st.title("AI BI agent")
    df=require()
    nums,dims=recommend_fields(df)
    st.caption("Get an evidence-backed business briefing, compare multiple segments and identify next actions in one click.")
    focus=st.radio("Investigation focus",["Overview","Segment performance","Data quality"],horizontal=True)
    with st.expander("Investigation settings",expanded=False):
        a,b,c=st.columns(3)
        metric=a.selectbox("Business metric",nums or [None])
        dim=b.selectbox("Segment dimension",dims or [None])
        date_options=[None]+dates(df)
        date=c.selectbox("Time field (optional)",date_options,index=1 if len(date_options)>1 else 0)
        options=["sum","mean","median","min","max"]
        agent_agg=st.selectbox("Metric aggregation",options,index=options.index(default_aggregation(metric)),key="agent_agg_"+str(metric))
        agent_goal=st.text_input("Business question (optional Gemini)",placeholder="e.g. Which customer segments should I investigate?")
        use_gemini=st.toggle("Use connected Gemini for extra investigation steps",disabled=not bool(metric and dim))
        cfg=S.gemini_config
        shared=central_key()
        agent_key=shared or cfg.get("key","")
        agent_model=central_model() if shared else cfg.get("model",DEFAULT_MODEL)
        agent_consent=False
        if use_gemini:
            if shared: st.caption("Server-managed Gemini connection.")
            if not agent_key: st.info("Connect your API key once in AI chatbot.")
            agent_consent=st.checkbox("Allow sending the investigation goal and schema to Gemini (no rows sent).")
    agent_settings=(metric,dim,date,agent_agg,use_gemini,agent_goal,agent_model,focus)
    a_run,b_run=st.columns([2,1])
    auto_run=a_run.button("Run AI Business Analysis",type="primary",width="stretch",disabled=use_gemini and not(agent_consent and agent_key))
    manual_run=b_run.button("Run investigation",width="stretch",disabled=use_gemini and not(agent_consent and agent_key))
    if auto_run or manual_run:
        S.agents.pop(scope(),None);S.reports.pop(scope(),None)
        S.agent_settings[scope()]=agent_settings
        try:
            with st.spinner("Investigating data and comparing segments..."):
                r=advanced_brief(df,metric,dim,date,agent_agg,focus)
                S.agents[scope()]=r
                if use_gemini:
                    extra=ai_investigate(df,metric,dim,date,agent_goal or focus,agent_key,agent_model,agg=agent_agg)
                    r["findings"].extend(x for x in extra["findings"] if x not in r["findings"])
                    r["steps"].extend(x for x in extra["steps"] if x not in r["steps"])
                    r["tables"].update({k:v for k,v in extra["tables"].items() if k.startswith("AI query")})
                S.agents[scope()]=r
        except Exception as e: error(e)
    r=S.agents.get(scope())
    if r and S.agent_settings.get(scope())!=agent_settings:
        st.info("Settings changed. Run the investigation again.");r=None
    if r:
        for box,(label,value) in zip(st.columns(len(r["kpis"])),r["kpis"].items()): box.metric(label,value)
        st.subheader("Key findings")
        with st.container(border=True):
            for finding in r["findings"]: st.write("• "+finding)
        if "evidence" in r:
            st.subheader("Risks, opportunities & evidence")
            st.dataframe(r["evidence"],hide_index=True,width="stretch")
            table_download(r["evidence"],"Download evidence register","agent_evidence_register")
            st.subheader("Root-cause hypotheses")
            for item in r["hypotheses"]: st.write("• "+item)
            st.subheader("Predictive insight")
            st.info(r["forecast_note"])
            if "Forecast evidence" in r["tables"]:
                ft=r["tables"]["Forecast evidence"]
                chart(px.line(ft,x="date",y=["actual","forecast"],markers=True,labels={"value":"Metric","variable":"Series"}))
            st.subheader("Evidence-linked action plan")
            for item in r["action_plan"]: st.write("• "+item)
        st.subheader("Recommended next actions")
        for i,action in enumerate(r.get("actions",[]),1):
            st.write(f"{i}. {action}")
        if r["tables"]:
            st.subheader("Evidence explorer")
            name=st.selectbox("Evidence view",list(r["tables"]))
            t=r["tables"][name]
            if len(t) and len(t.columns)>=2:
                if name=="Forecast evidence":
                    chart(px.line(t,x="date",y=["actual","forecast"],markers=True,title="Forecast evidence detail"))
                elif name.startswith("Segment evidence:"):
                    chart(px.bar(t,x=t.columns[2],y=t.columns[0],orientation="h",hover_data=["count"],text_auto=".3g").update_yaxes(autorange="reversed"))
                elif t.columns[0]=="date":
                    chart(px.line(t,x=t.columns[0],y=t.columns[1],markers=True))
                elif pd.api.types.is_numeric_dtype(t[t.columns[1]]):
                    chart(px.bar(t.head(15),x=t.columns[1],y=t.columns[0],orientation="h",text_auto=".3g").update_yaxes(autorange="reversed"))
            st.dataframe(t,hide_index=True,width="stretch")
            table_download(t,"Export evidence","agent_evidence")
        with st.expander("Investigation trail"):
            for i,step in enumerate(r["steps"],1): st.write(f"{i}. {step}")
        st.caption("Recommendations are evidence-based investigation priorities, not causal claims or autonomous business actions.")
        report_model=build_report(ds,df,view,r,S.experiments.get(scope()))
        d1,d2,d3=st.columns(3)
        d1.download_button("Download agent PDF",structured_pdf(report_model),"insightx_agent_report.pdf","application/pdf",width="stretch")
        d2.download_button("Download Markdown report",report_markdown(report_model),"insightx_agent_report.md","text/markdown",width="stretch")
        d3.button("Open Reports",on_click=navigate,args=(PAGES[8],),width="stretch")

elif page == PAGES[8]:
    st.title("Reports & exports")
    df = require()
    q = quality(df)
    rawq = quality(ds.raw)
    currentq = quality(ds.current)
    r=S.agents.get(scope())
    record=S.experiments.get(scope())
    model=build_report(ds,df,view,r,record)
    _,components,issues=assess(df)
    report=report_markdown(model)
    st.caption(f"{selected} · {view} view · Revision {ds.version}")
    a,b,c=st.columns(3)
    a.metric("Records",f"{q['rows']:,}")
    b.metric("Quality score",f"{q['score']:.2f}/100")
    c.metric("Missing cells",f"{q['missing']:,}")
    a,b,c=st.columns(3)
    a.download_button("Download PDF report",structured_pdf(model),"insightx_report.pdf","application/pdf",type="primary")
    b.download_button("Download report (Markdown)",report,"insightx_report.md","text/markdown")
    c.download_button("Download active dataset (CSV)",safe_csv(df),"insightx_data.csv","text/csv")
    st.subheader("Report preview")
    for i,section in enumerate(model["sections"]):
        with st.expander(section["title"],expanded=i<2):
            for para in section["paragraphs"]: st.write(para)
            for title,t in section["tables"]:
                st.markdown("**"+title+"**")
                st.dataframe(t,hide_index=True,width="stretch")
    if st.button("Prepare Excel quality workbook"):
        try:
            buffer = io.BytesIO()
            # Protect against spreadsheet formula injection in text fields.
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                pd.DataFrame([rawq, currentq], index=["Raw", "Current"]).to_excel(
                    writer, sheet_name="Quality"
                )
                components.to_excel(writer, sheet_name="Score breakdown", index=False)
                spreadsheet_safe_frame(issues).to_excel(writer, sheet_name="Issues", index=False)
                safe_audit = spreadsheet_safe_frame(missing_audit(df))
                safe_audit.to_excel(writer, sheet_name="Schema", index=False)
                if ds.versions:
                    spreadsheet_safe_frame(pd.DataFrame(ds.versions[-1][1])).to_excel(writer, sheet_name="Cleaning log", index=False)
                # Include the same summary and next steps shown in PDF.
                spreadsheet_safe_frame(pd.DataFrame({"Executive summary":model["sections"][0]["paragraphs"]})).to_excel(writer,sheet_name="Executive summary",index=False)
                actions=model["sections"][-1]["paragraphs"]
                spreadsheet_safe_frame(pd.DataFrame({"Recommended action":actions})).to_excel(writer,sheet_name="Next steps",index=False)
                for title,sheetname in [("Evidence register","Evidence register"),("Root-cause hypotheses","Hypotheses"),("Predictive insight","Agent forecast"),("Evidence-linked action plan","Agent action plan")]:
                    section=next((sec for sec in model["sections"] if sec["title"]==title),None)
                    if section:
                        table=section["tables"][0][1] if section["tables"] else pd.DataFrame({"Details":section["paragraphs"]})
                        spreadsheet_safe_frame(table).to_excel(writer,sheet_name=sheetname,index=False)
                findings=next((section for section in model["sections"] if section["title"]=="Business findings"),None)
                if findings:
                    spreadsheet_safe_frame(pd.DataFrame({"Findings":findings["paragraphs"]})).to_excel(writer,sheet_name="BI Findings",index=False)
                    for i,(name,t) in enumerate(findings["tables"]): spreadsheet_safe_frame(t).to_excel(writer,sheet_name=f"Evidence {i+1}",index=False)
                if record and record[0] in ("supervised","forecast"):
                    spreadsheet_safe_frame(record[1]["scores"]).to_excel(writer,sheet_name="Model scores",index=False)
                from openpyxl.styles import Font, PatternFill, Alignment
                from openpyxl.utils import get_column_letter
                for ws in writer.book.worksheets:
                    ws.freeze_panes="A2"
                    ws.auto_filter.ref=ws.dimensions
                    for cell in ws[1]:
                        cell.fill=PatternFill("solid",fgColor="7857C2")
                        cell.font=Font(bold=True,color="FFFFFF")
                        cell.alignment=Alignment(vertical="center",wrap_text=True)
                    ws.row_dimensions[1].height=28
                    for i, col in enumerate(ws.iter_cols(),1):
                        max_length=max((len(str(cell.value or "")) for cell in col),default=12)
                        ws.column_dimensions[get_column_letter(i)].width=max(12,min(65,max_length+3))
                    for cells in ws.iter_rows(min_row=2):
                        height=18
                        for cell in cells:
                            if cell.row%2==0: cell.fill=PatternFill("solid",fgColor="F2EDFC")
                            cell.alignment=Alignment(vertical="top",wrap_text=True)
                            width=ws.column_dimensions[cell.column_letter].width
                            height=max(height,min(120,15*(1+len(str(cell.value or ""))//max(8,int(width)-4))))
                        ws.row_dimensions[cells[0].row].height=height
            S.reports[scope()] = buffer.getvalue()
        except Exception as e:
            error(e)
    if scope() in S.reports:
        st.download_button(
            "Download Excel report",
            S.reports[scope()],
            "insightx_quality.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    st.caption(
        "CSV exports escape potentially dangerous spreadsheet formulas; original bytes remain available separately."
    )
