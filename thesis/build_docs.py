import os, subprocess; os.chdir("/tmp/claude-0/-home-claude/4b5aaa11-fbb6-5d41-9b1d-6d355e365ad3/scratchpad/soku"); OUT = "../out7/"
subprocess.run(["pandoc", "thesis/Chapter4.md", "-f", "markdown+pipe_tables+tex_math_dollars", "-o", "ch4.html", "--standalone", "--mathml", "--metadata", "title=Chapter 4: Results and Discussion", "--resource-path=."], check=True)
from playwright.sync_api import sync_playwright
css = """body{font-family:'Times New Roman',serif;font-size:12pt;max-width:none;margin:0;padding:0;line-height:1.35}
h1,h2,h3{font-family:Helvetica,Arial,sans-serif;color:#1f3a5f} h1{font-size:18pt} h2{font-size:14pt;margin-top:22px}
table{border-collapse:collapse;width:100%;font-size:9pt;margin:8px 0} th,td{border:1px solid #999;padding:3px 5px;vertical-align:top} th{background:#eef2f6}
img{max-width:100%;height:auto} figcaption,p.caption{font-style:italic;font-size:11pt} figure{margin:12px 0}"""
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(); pg.goto("file://" + os.path.abspath("ch4.html")); pg.add_style_tag(content=css); pg.wait_for_timeout(1500)
    pg.pdf(path=OUT + "Soku13_Chapter4_Results_and_Discussion.pdf", format="A4", margin={"top": "20mm", "bottom": "20mm", "left": "20mm", "right": "20mm"}, print_background=True); b.close()
subprocess.run(["pandoc", "thesis/Chapter4.md", "-f", "markdown+pipe_tables+tex_math_dollars", "-o", OUT + "Soku13_Chapter4_Results_and_Discussion.docx", "--resource-path=."], check=True)
from docx import Document; from docx.shared import Pt; from docx.oxml.ns import qn; from docx.oxml import OxmlElement
d = Document(OUT + "Soku13_Chapter4_Results_and_Discussion.docx")
for st in d.styles:
    try:
        if st.font is not None and st.type == 1: st.font.name = "Times New Roman"; st.font.size = Pt(12) if not st.name.startswith("Heading") else st.font.size; st._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Times New Roman")
    except Exception: pass
for t in d.tables:
    tblPr = t._tbl.tblPr; bd = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"): el = OxmlElement("w:" + e); el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "4"); el.set(qn("w:color"), "808080"); bd.append(el)
    tblPr.append(bd)
    for r in t.rows:
        for c in r.cells:
            for pgh in c.paragraphs:
                for run in pgh.runs: run.font.size = Pt(9)
d.save(OUT + "Soku13_Chapter4_Results_and_Discussion.docx"); print("ok")
