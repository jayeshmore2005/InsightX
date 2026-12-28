"""Simple, theme-aware overview backed by full-dataset aggregates."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .analytics import monthly, dates, default_aggregation
from .datesafe import parse_dates, year_fields
from html import escape
from .cleaning import measures, protected
from .data import safe_csv
from .intelligence import field

PALETTES = {
    "Lavender Mist": ["#7952D3","#E15C99","#30A9B9","#F6A844","#497E91","#D45687","#7D9937","#A39FD0"],
    "Sky Glass": ["#2569DE","#13AAA4","#8861DA","#F3A246","#497E91","#D45687","#7D9937","#A39FD0"],
    "Peach & Sage": ["#DB603B","#258A79","#ECAD36","#7E68BD","#497E91","#D45687","#7D9937","#A39FD0"],
    "Aurora Mint": [
        "#087969",
        "#9390FF",
        "#60BDFB",
        "#F2A6CF",
        "#FFC46E",
        "#C1E281",
        "#E28B86",
        "#94B2BE",
    ],
    "Cosmic Violet": [
        "#6844B1",
        "#FF80C5",
        "#6ADFFC",
        "#8594FF",
        "#FFD27D",
        "#EA8C81",
        "#7EE9CD",
        "#A4ACCB",
    ],
    "Sunset Coral": [
        "#BA4935",
        "#FFCB70",
        "#68E4D5",
        "#C594FF",
        "#FC92C8",
        "#63B9FF",
        "#A8D293",
        "#DCBCAC",
    ],
}


def theme_css(name):
    a, b, c = PALETTES[name][:3]
    tint={"Lavender Mist":"#f4edff","Sky Glass":"#e7f3ff","Peach & Sage":"#fff2e4"}.get(name,"#f5f6ff")
    return f"<style>:root{{--main:{a};--second:{b};--tint:{tint};--aura:{a}31;--haze:{b}29;--cool:{c}17;--active:{a}1c;--shine:{a}20}}</style>"


def draw(fig, colors, title, key, h=295):
    fig.update_layout(
        template="plotly_white",
        height=h,
        title=dict(text=title, font=dict(size=17,weight=600, color="#182c45"), x=0.055, y=0.9),
        font=dict(family="Arial", size=12, color="#455673"),
        margin=dict(l=22, r=25, t=68, b=22),
        colorway=colors,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#101933", font_color="white"),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, automargin=True, zeroline=False)
    fig.update_yaxes(
        gridcolor="rgba(66,90,135,.13)", automargin=True, zeroline=False, nticks=5
    )
    st.plotly_chart(
        fig, theme=None, width="stretch", key=key, config={"displayModeBar": True, "displaylogo":False,"scrollZoom":False,"toImageButtonOptions":{"format":"png","filename":key,"scale":2}}
    )


def dashboard(df, colors):
    nums = measures(df)
    dt = [d for d in dates(df) if df[d].notna().any()]
    cats = [
        c
        for c in df
        if (c not in nums + dt or c in year_fields(df)) and not protected(df, c) and 1 < df[c].nunique() <= 200
    ]
    nums.sort(key=lambda c: 0 if field(c) in ("revenue", "sales", "amount") else 1)
    cats.sort(key=lambda c: 0 if field(c) in ("category", "product_category") else 1)
    a, b = st.columns(2)
    m = a.selectbox(
        "Measure",
        nums + [None],
        format_func=lambda c: "Row count" if c is None else c.replace("_", " ").title(),
        key="dash_measure",
    )
    g = b.selectbox(
        "Compare by",
        cats or [None],
        format_func=lambda c: c.replace("_", " ").title() if c else "All rows",
        key="dash_group",
    )
    agg = st.selectbox("Aggregation", ["sum","mean","median","min","max"], index=["sum","mean","median","min","max"].index(default_aggregation(m)), format_func=str.title, key="dash_agg_"+str(m)) if m else "count"
    with st.expander("Customize charts"):
        left,right=st.columns(2)
        top_n=left.slider("Top segments",3,20,8)
        bins=right.slider("Histogram detail",10,60,30,5)
        chart_size=left.selectbox("Chart size",["Balanced","Large","Compact"])
        trend_style=right.radio("Trend style",["Area","Line","Column"],horizontal=True)
        orientation=left.radio("Ranking layout",["Horizontal","Vertical"],horizontal=True)
    height={"Balanced":295,"Large":420,"Compact":245}[chart_size]
    small_height=max(235,height-30)
    x = df[m] if m else pd.Series(1, index=df.index)
    if x.dropna().empty:
        st.info("This field has no numeric observations. Choose another measure.")
        return
    label = m.replace("_", " ").title() if m else "Rows"
    fmt = lambda v: f"{v:,.2f}".rstrip("0").rstrip(".")
    labels = (
        df[g].astype("string").fillna("Missing").str.strip().replace("", "Missing")
        if g
        else pd.Series("All rows", index=df.index)
    )
    grouped=x.groupby(labels,dropna=False)
    sums=(grouped.sum(min_count=1) if agg in ("sum","count") else getattr(grouped,agg)()).dropna().sort_values(ascending=False)
    if sums.empty:
        st.info("No observed values in these segments.")
        return
    overall=x.sum(min_count=1) if agg in ("sum","count") else getattr(x,agg)()
    agg_label="Total" if agg in ("sum","count") else agg.title()
    cols = st.columns(4)
    for box, name, num, ic in zip(
        cols,
        [agg_label+" "+label, "Median" if m else "Segments", "Top segment", "Rows"],
        [
            fmt(overall),
            fmt(x.median()) if m else len(sums),
            str(sums.index[0]),
            f"{len(df):,}",
        ],
        ["payments", "functions", "award_star", "table_rows"],
    ):
        box.metric(f":material/{ic}: {name}", num)
    st.caption("Hover for values • use chart toolbar to zoom, pan, reset or save PNG.")
    a, b = st.columns([1.55, 1])
    with a:
        if dt:
            date = st.selectbox("Trend date", dt) if len(dt) > 1 else dt[0]
            t = monthly(df, date, m, agg="sum" if not m else agg)
            f = go.Figure(
                go.Scatter(
                    x=t.date,
                    y=t.value,
                    fill="tozeroy",
                    fillgradient=dict(
                        type="vertical",
                        colorscale=[[0, "rgba(0,0,0,0)"], [1, colors[0]]],
                    ),
                    mode="lines+markers",
                    marker=dict(size=5, color=colors[0]),
                    line=dict(width=3, color=colors[0],shape="spline",smoothing=.54),
                    hovertemplate="%{x|%b %Y}  ·  %{y:,.2f}<extra></extra>",
                )
            )
            if trend_style=="Column":
                f=go.Figure(go.Bar(x=t.date,y=t.value,marker_color=colors[0],marker_cornerradius=5))
            elif trend_style=="Line":
                f.update_traces(fill=None,fillgradient=None)
            f.update_xaxes(tickformat="%b %y", nticks=7)
            draw(f, colors, "Monthly " + agg_label.lower() + " " + label.lower(), "main_trend",height)
        else:
            f = go.Figure(go.Histogram(x=x, nbinsx=bins, marker_color=colors[0]))
            draw(f, colors, label + " distribution", "main_dist",height)
    # Never display share of group averages. For nonadditive measures, show actual row composition instead.
    pie_sums=sums if agg in ("sum","count") and sums.min()>=0 and sums.sum()>0 else labels.value_counts()
    share_label=label+" share" if pie_sums is sums else "Row composition"
    top=pie_sums.head(6).copy()
    if len(pie_sums)>6:
        other="Remaining groups"
        while other in pie_sums.index: other+=" (other)"
        top=pd.concat([top,pd.Series([pie_sums.iloc[6:].sum()],index=[other])])
    with b:
        if pie_sums.min()>=0 and pie_sums.sum()>0 and len(pie_sums)>1:
            f = go.Figure(
                go.Pie(
                    labels=top.index,
                    values=top,
                    hole=0.71,
                    sort=False,
                    textinfo="none",
                    marker=dict(colors=colors, line=dict(color="#ffffff", width=3)),
                    domain=dict(x=[0, 0.56], y=[0.02, 1]),
                    hovertemplate="%{label}<br>%{value:,.2f} · %{percent}<extra></extra>",
                )
            )
            f.add_annotation(
                x=0.28,
                y=0.51,
                xanchor="center",
                yanchor="middle",
                xref="paper",
                yref="paper",
                text=f"<b>{len(pie_sums)}</b><br>groups",
                showarrow=False,
                font_size=15,
            )
            for j, (name, v) in enumerate(top.items()):
                f.add_annotation(
                    x=0.59,
                    y=0.5 + (len(top) - 1 - 2 * j) * 0.066,
                    xanchor="left",
                    yanchor="middle",
                    xref="paper",
                    yref="paper",
                    text=f"<span style='color:{colors[j]}'>●</span> {escape(str(name)[:12])}  {v/pie_sums.sum():.0%}",
                    showarrow=False,
                    font_size=12,
                )
            draw(f, colors, share_label, "main_share",height)
        else:
            draw(
                go.Figure(go.Box(y=x, marker_color=colors[1], name=label)),
                colors,
                "Spread and outliers",
                "spread",height,
            )
    a, b = st.columns([1.55, 1])
    with a:
        t = sums.head(top_n)
        f = go.Figure(
            go.Bar(
                y=t.index.astype(str),
                x=t,
                orientation="h",
                marker=dict(color=[colors[i%len(colors)] for i in range(len(t))], cornerradius=7),
                texttemplate="%{x:,.2f}",
                textposition="auto",
                hovertemplate="%{y} · %{x:,.2f}<extra></extra>",
            )
        )
        if orientation=="Vertical":
            f=go.Figure(go.Bar(x=t.index.astype(str),y=t,marker=dict(color=[colors[i%len(colors)] for i in range(len(t))],cornerradius=6)))
            f.update_xaxes(type="category",tickangle=-30)
        else:
            f.update_yaxes(autorange="reversed", showgrid=False, type="category")
        f.update_layout(bargap=0.35)
        draw(f, colors, "Top segments · " + agg_label.lower() + " " + label.lower(), "main_rank", small_height)
    with b:
        if m:
            f = go.Figure(
                go.Histogram(
                    x=x, nbinsx=bins, marker=dict(color=colors[1], cornerradius=4)
                )
            )
            f.update_layout(bargap=0.13)
            if dt:
                draw(f, colors, label + " distribution", "main_hist", small_height)
            else:
                draw(
                    go.Figure(go.Box(x=x, name=label, marker_color=colors[1])),
                    colors,
                    "Median and outliers",
                    "main_box",
                    small_height,
                )
        else:
            draw(go.Figure(go.Bar(x=sums.head(12).index.astype(str), y=sums.head(12), marker_color=colors[2])), colors, "Row count by segment", "main_count", small_height)
    with st.expander("Underlying grouped data"):
        table=sums.rename("value").rename_axis(g or "group").reset_index()
        st.dataframe(table,hide_index=True,width="stretch")
        st.download_button("Export chart data",safe_csv(table),"dashboard_groups.csv","text/csv",key="dash_export")
    st.caption(
        f"Highest {agg_label.lower()} · {sums.index[0]} ({fmt(sums.iloc[0])}). Based on {x.count():,} non-null values. "
        + (f"Trend uses {date}; {int(parse_dates(df[date]).isna().sum())} missing/invalid/ambiguous dates excluded." if dt else "")
    )
