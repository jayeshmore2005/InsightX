"""Printable report export; plain user-controlled text is escaped."""

import io
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer


def pdf_report(markdown):
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="InsightBody",
            parent=styles["BodyText"],
            fontSize=10,
            leading=14,
            spaceAfter=6,
            textColor=colors.HexColor("#24364f"),
            allowWidows=0,
        )
    )
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=45,
        rightMargin=45,
        topMargin=45,
        bottomMargin=45,
        title="InsightX analytical report",
    )
    story = []
    for line in markdown.splitlines():
        if not line.strip():
            story.append(Spacer(1, 5))
            continue
        style = (
            styles["Title"]
            if line.startswith("# ")
            else styles["Heading2"] if line.startswith("## ") else styles["InsightBody"]
        )
        line = line.removeprefix("## ").removeprefix("# ")
        story.append(Paragraph(escape(line), style))

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor("#63738a"))
        canvas.drawString(45, 25, "InsightX | Analytical workbench")
        canvas.drawRightString(A4[0] - 45, 25, str(doc.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=page, onLaterPages=page)
    return buffer.getvalue()


def build_report(ds, df, view, agent=None, experiment=None):
    """Report structure shared by on-screen view, Markdown, and styled PDF."""
    import pandas as pd
    from .cleaning import quality
    from .intelligence import assess
    from .briefing import quality_conclusion, business_brief
    raw,current=quality(ds.raw),quality(ds.current)
    q=raw if view=="Raw" else current
    assessment=assess(df)
    _,components,issues=assessment
    conclusion=quality_conclusion(df,ds.raw,q,assessment)
    comparison=pd.DataFrame([
        {"Metric":"Rows","Raw":f"{raw['rows']:,}","Current":f"{current['rows']:,}"},
        {"Metric":"Fields","Raw":f"{raw['columns']:,}","Current":f"{current['columns']:,}"},
        {"Metric":"Missing cells","Raw":f"{raw['missing']:,}","Current":f"{current['missing']:,}"},
        {"Metric":"Exact duplicates","Raw":f"{raw['duplicates']:,}","Current":f"{current['duplicates']:,}"},
        {"Metric":"Quality score /100","Raw":f"{raw['score']:.2f}","Current":f"{current['score']:.2f}"},
    ])
    sections=[{"title":"Executive summary","paragraphs":[conclusion["headline"]]+conclusion["details"],"tables":[]},
        {"title":"Data quality assessment","paragraphs":[conclusion["limitation"]],"tables":[("Raw vs current",comparison),("Quality dimensions",components)]}]
    if not issues.empty:
        sections[-1]["tables"].append(("Top review items (up to 15)",issues[["dimension","check","issues"]].sort_values("issues",ascending=False).head(15)))
    if ds.versions and view=="Current":
        sections.append({"title":"Cleaning audit","paragraphs":["Latest committed revision. Raw data was preserved."],"tables":[("Transformations",pd.DataFrame(ds.versions[-1][1])[["step","detail"]].head(30))]})
    try:
        b=agent or business_brief(df)
        tables=[(name,t.head(20)) for name,t in list(b["tables"].items())] if "evidence" in b else [(name,t.head(10)) for name,t in list(b["tables"].items())[:3]]
        if "Forecast evidence" in b["tables"]: tables=[(name, pd.concat([t.head(10),b["tables"][name].tail(3)]).drop_duplicates() if name=="Forecast evidence" else t) for name,t in tables]
        sections.append({"title":"Business findings","paragraphs":b["findings"] if "evidence" in b else b["findings"][:12],"tables":tables})
        if "evidence" in b:
            sections.append({"title":"Evidence register","paragraphs":["Risk and opportunity findings are descriptive, not causal."],"tables":[("Evidence-linked findings",b["evidence"])]})
            sections.append({"title":"Root-cause hypotheses","paragraphs":b["hypotheses"],"tables":[]})
            sections.append({"title":"Predictive insight","paragraphs":[b["forecast_note"]],"tables":[]})
            sections.append({"title":"Evidence-linked action plan","paragraphs":b["action_plan"],"tables":[]})
        actions=b.get("actions") or [b["recommendation"]]
    except ValueError as e:
        sections.append({"title":"Business findings","paragraphs":["No suitable quantitative briefing could be produced: "+str(e)],"tables":[]})
        actions=[]
    if experiment:
        kind,r,target=experiment
        if kind in ("supervised","forecast"):
            paragraphs=[f"Target / metric: {target}",f"Best exploratory candidate: {r['best']}","These are holdout comparison results, not an independent final validation or performance guarantee."]
            if kind=="supervised":
                paragraphs.append(f"Training: {r['training']:,} · Holdout: {r['testing']:,} · {r['split_method']}")
                paragraphs.append("Features: "+", ".join(r["features"]))
            tables=[("Model comparison",r["scores"])]
            if kind=="forecast": tables.append(("Forecast",r["forecast"]))
        else:
            paragraphs=["K-means descriptive segmentation; cluster identifiers are not rankings."]
            tables=[("Cluster profiles",r[1].reset_index())]
        sections.append({"title":"Prediction & modelling","paragraphs":paragraphs,"tables":tables})
    else:
        sections.append({"title":"Prediction & modelling","paragraphs":["No saved model experiment for this data revision. Run Prediction lab to include results."],"tables":[]})
    sections.append({"title":"Recommended next steps","paragraphs":list(dict.fromkeys(conclusion["actions"]+actions))[:9],"tables":[]})
    return {"dataset":ds.name,"view":view,"revision":ds.version,"sha256":ds.metadata.get("sha256",""),"quality":q,"sections":sections}

def _format_cell(v):
    import pandas as pd
    if pd.isna(v): return "Not assessed / missing"
    if isinstance(v,float): return f"{v:,.2f}"
    return str(v)

def report_markdown(report):
    lines=["# InsightX | Business intelligence report",f"**Dataset:** {report['dataset']}  ",f"**View:** {report['view']} · **Revision:** {report['revision']}",""]
    for s in report["sections"]:
        lines += ["## "+s["title"],""]+["- "+str(x) for x in s["paragraphs"]]+[""]
        for title,t in s["tables"]:
            def clean(x): return _format_cell(x).replace("|","\\|").replace("\n"," ")
            lines += ["### "+title,"| "+" | ".join(map(clean,t.columns))+" |","| "+" | ".join(["---"]*len(t.columns))+" |"]
            lines += ["| "+" | ".join(map(clean,row))+" |" for row in t.itertuples(index=False,name=None)]
            lines.append("")
    lines += ["---",f"Source SHA-256: {report['sha256']}"]
    return "\n".join(lines)

def structured_pdf(report):
    """Paginated executive report with styled metric tiles and repeating table headers."""
    from reportlab.platypus import Table, TableStyle, KeepTogether
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.colors import HexColor
    out=io.BytesIO()
    violet=HexColor("#7353BD"); ink=HexColor("#25314B"); pale=HexColor("#F2EDFC")
    styles=getSampleStyleSheet()
    body=ParagraphStyle("B",parent=styles["BodyText"],fontName="Helvetica",fontSize=9.4,leading=13,spaceAfter=5,textColor=ink,splitLongWords=True)
    heading=ParagraphStyle("H",parent=styles["Heading2"],fontName="Helvetica-Bold",fontSize=14,leading=17,textColor=violet,spaceBefore=12,spaceAfter=7,keepWithNext=True)
    sub=ParagraphStyle("S",parent=body,fontName="Helvetica-Bold",fontSize=10,spaceBefore=6,keepWithNext=True)
    cell=ParagraphStyle("Cell",parent=body,fontSize=8,leading=10,spaceAfter=0)
    header=ParagraphStyle("Header",parent=cell,fontName="Helvetica-Bold",textColor=colors.white)
    title=ParagraphStyle("Cover",parent=styles["Title"],fontName="Helvetica-Bold",fontSize=23,leading=27,textColor=ink,alignment=TA_LEFT)
    def p(v,sty=body):
        text=str(v).replace("₹","INR ").replace("×"," x ").replace("→"," to ").replace("·"," / ").replace("–","-").replace("—","-").replace("≤","<=")
        return Paragraph(escape(text).replace("\n","<br/>"),sty)
    doc=SimpleDocTemplate(out,pagesize=A4,leftMargin=42,rightMargin=42,topMargin=52,bottomMargin=42,title="InsightX | Business intelligence report")
    story=[p("Business intelligence report",title),p(f"{report['dataset']}  |  {report['view']} data  |  Revision {report['revision']}"),Spacer(1,10)]
    q=report["quality"]
    tiles=Table([[p("RECORDS",sub),p("QUALITY SCORE /100",sub),p("MISSING CELLS",sub)],[p(f"{q['rows']:,}",title),p(f"{q['score']:.2f}",title),p(f"{q['missing']:,}",title)]],colWidths=[doc.width/3]*3)
    tiles.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),pale),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,1),(-1,1),10)]))
    story.append(tiles)
    for section in report["sections"]:
        story.append(p(section["title"],heading))
        story.extend(p(x) for x in section["paragraphs"])
        for name,t in section["tables"]:
            if not len(t.columns): continue
            story.append(p(name,sub))
            data=[[p(c,header) for c in t.columns]]
            data += [[p(_format_cell(v)[:1400],cell) for v in row] for row in t.itertuples(index=False,name=None)]
            # Wide text field gets proportionally more space; small table fits page width.
            if len(t.columns)==2 and "detail" in t.columns:
                widths=[doc.width*.22,doc.width*.78]
            elif "check" in t.columns and len(t.columns)==3:
                widths=[doc.width*.22,doc.width*.63,doc.width*.15]
            else:
                widths=[doc.width/len(t.columns)]*len(t.columns)
            table=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT",splitByRow=1,splitInRow=1)
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),violet),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,pale]),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),("LINEBELOW",(0,0),(-1,0),.5,violet)]))
            story.extend([table,Spacer(1,7)])
    story.append(p("Source SHA-256: "+report["sha256"],cell))
    def page(canvas,doc):
        canvas.saveState()
        canvas.setFillColor(violet);canvas.rect(0,A4[1]-6,A4[0],6,fill=1,stroke=0)
        canvas.setFont("Helvetica-Bold",9);canvas.drawString(42,A4[1]-29,"InsightX Pro")
        canvas.setFillColor(ink);canvas.setFont("Helvetica",8);canvas.drawRightString(A4[0]-42,A4[1]-29,"Analytical report")
        canvas.setStrokeColor(pale);canvas.line(42,31,A4[0]-42,31)
        canvas.drawString(42,19,"InsightX | Local analytical workbench");canvas.drawRightString(A4[0]-42,19,f"Page {doc.page}")
        canvas.restoreState()
    doc.build(story,onFirstPage=page,onLaterPages=page)
    return out.getvalue()
