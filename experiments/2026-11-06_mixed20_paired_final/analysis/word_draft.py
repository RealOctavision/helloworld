"""Rebuild the editable paper from the Korean Markdown source. Requires python-docx."""

from pathlib import Path
import re
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

base=Path(__file__).resolve().parents[3]/'reports/2026-11-06_혼합20_최종실험'
d=Document()
sec=d.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.top_margin=Cm(2.05);sec.bottom_margin=Cm(2.1)
sec.left_margin=Cm(2.1);sec.right_margin=Cm(2.1)
sec.header_distance=Cm(.85);sec.footer_distance=Cm(.85)
font='Apple SD Gothic Neo'
for style_name,size,spacing,after,color in [('Normal',11.35,1.32,7,'22272B'),('Title',23,1.12,10,'111111'),('Heading 1',21,1.17,14,'111111'),('Heading 2',15,1.25,9,'192B38'),('Heading 3',12,1.25,12,'425464')]:
    st=d.styles[style_name];st.font.name=font;st.font.size=Pt(size)
    st.font.color.rgb=RGBColor.from_string(color)
    st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),font)
    st.paragraph_format.space_before=Pt(0 if style_name!='Heading 2' else 5)
    st.paragraph_format.space_after=Pt(after);st.paragraph_format.line_spacing=spacing
    if style_name!='Normal':st.font.bold=True
    for b in st.element.xpath('.//w:pBdr'):b.getparent().remove(b)
break_next=False
def add(text='',style=None):
    global break_next
    p=d.add_paragraph(style=style)
    if break_next:
        p.paragraph_format.page_break_before=True
        break_next=False
    for part in re.split(r'(\*\*.*?\*\*)',text):
        r=p.add_run(part.strip('*') if part.startswith('**') else part)
        if part.startswith('**'):r.bold=True
    return p
header=sec.header.paragraphs[0]
h=header.add_run('캡스톤디자인 1조     /     QUIC 서비스 분류');h.font.name=font;h.font.size=Pt(8);h.font.color.rgb=RGBColor.from_string('586B76')
foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=foot.add_run('연구논문 초고     ·     ');r.font.size=Pt(8)
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld)
def make_table(lines):
    matrix=[[c.strip() for c in line.strip('|').split('|')] for line in lines]
    matrix=[row for row in matrix if not all(re.fullmatch(r'[:\- ]+',cell) for cell in row)]
    n=len(matrix[0]); assert all(len(row)==n for row in matrix)
    w={2:[7.6,9.2],3:[5.0,4.35,7.45],4:[6.2,3.53,3.53,3.54],5:[5.2,2.9,3.05,2.95,2.70]}[n]
    if n==3 and '4월' in matrix[0][1]:w=[9.8,3.5,3.5]
    if n==3 and '용도'==matrix[0][0]:w=[3.7,3.4,9.7]
    t=d.add_table(rows=len(matrix),cols=n);t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for i,col in enumerate(t.columns):col.width=Cm(w[i])
    pr=t._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for name in ['top','bottom','insideH','left','right','insideV']:
        b=OxmlElement('w:'+name);b.set(qn('w:val'),'single' if name in ['top','bottom','insideH'] else 'nil');b.set(qn('w:sz'),'6' if name!='insideH' else '3');b.set(qn('w:color'),'BAC8CD');borders.append(b)
    pr.append(borders)
    mar=OxmlElement('w:tblCellMar')
    for name,value in [('top',54),('bottom',54),('left',65),('right',65)]:
        e=OxmlElement('w:'+name);e.set(qn('w:w'),str(value));e.set(qn('w:type'),'dxa');mar.append(e)
    pr.append(mar)
    for i,row in enumerate(matrix):
        for j,value in enumerate(row):
            c=t.cell(i,j);c.width=Cm(w[j]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=c.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.18
            run=p.add_run(value);run.font.name=font;run.font.size=Pt(10);run.bold=(i==0)
            if i==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E8EFF1');c._tc.get_or_add_tcPr().append(sh)
        tr_pr=t.rows[i]._tr.get_or_add_trPr();tr_pr.append(OxmlElement('w:cantSplit'))
    p=d.add_paragraph();p.paragraph_format.line_spacing=1;p.paragraph_format.space_after=Pt(0);p.add_run().font.size=Pt(3);p.paragraph_format.line_spacing=Pt(4)
lines=(base/'논문초고.md').read_text().splitlines()
i=0
while i<len(lines):
    line=lines[i].strip();i+=1
    if not line:continue
    if line.startswith('|'):
        table=[line]
        while i<len(lines) and lines[i].startswith('|'):table.append(lines[i].strip());i+=1
        make_table(table)
    elif line.startswith('<!-- page'):
        break_next=True
    elif line.startswith('!['):
        match=re.fullmatch(r'!\[(.*?)\]\((.*?)\)',line)
        fig=d.add_paragraph()
        fig.paragraph_format.space_before=Pt(1)
        fig.paragraph_format.space_after=Pt(3)
        fig.alignment=WD_ALIGN_PARAGRAPH.CENTER
        fig.add_run().add_picture(str(base/match.group(2)),width=Cm(15))
        cap=d.add_paragraph()
        cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after=Pt(3)
        run=cap.add_run(match.group(1));run.font.size=Pt(9.4);run.font.color.rgb=RGBColor.from_string('3A4B55')
    elif line.startswith('### '):add(line[4:],'Heading 3' if len(d.paragraphs)<4 else 'Heading 2')
    elif line.startswith('## '):add(line[3:],'Heading 1' if re.match(r'## [0-9]',line) else 'Heading 2')
    elif line.startswith('# '):add(line[2:].replace(' 월간 성능 보존','\n월간 성능 보존'),'Title')
    else:
        p=add(line)
        if re.match(r'^\[\d+\]',line):
            p.paragraph_format.space_after=Pt(5);p.paragraph_format.line_spacing=1.18
            for rr in p.runs:rr.font.size=Pt(9.6)
d.core_properties.title='소량 라벨로 학습한 QUIC 서비스 분류기의 월간 성능 보존'
d.core_properties.author='캡스톤디자인 1조'
d.save(base/'논문초고.docx')
