"""Turn report/rapport.md into the Word report, with the private figures inserted.

python -m src.build_report --author "Prénom Nom"
Output: report/private/rapport.docx (git-ignored, because it contains real MRI images).
rapport.md only holds links to the private figures. This script prints counts only.
It understands only the Markdown used in rapport.md: titles, paragraphs, lists, tables, figures.
Word must be installed: it fills the table of contents and counts the pages.
"""
import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

SOURCE = Path("report/rapport.md")
OUTPUT = Path("report/private/rapport.docx")
PAGE_WIDTH, MAX_HEIGHT = 16.0, 19.5  # cm available for a figure (A4, 2.5 cm margins)

# "![Figure 1 : caption](path)" or, for an image that must not be on GitHub,
# "[Figure 3 (privée) : caption](path)"
FIGURE = re.compile(r"^!?\[(Figure (\d+)(?: \(privée\))? : .+)\]\((.+)\)$")
ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")
INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+`)")


def add_field(paragraph, code, placeholder=""):
    """A Word field (page number, table of contents): Word computes its value."""
    for kind, text in (("begin", None), (None, code), ("separate", None), ("text", placeholder),
                       ("end", None)):
        run = paragraph.add_run()
        if kind is None:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        elif kind == "text":
            run.text = text
            continue
        else:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        run._r.append(element)


def add_text(paragraph, text, size=None):
    """Bold, italic and code inside a line. Bold may contain code."""
    def add(part, bold=False, italic=False):
        for piece in INLINE.split(part):
            if piece.startswith("**") and len(piece) > 4:
                add(piece[2:-2], True, italic)
            elif piece.startswith("`") and len(piece) > 2:
                style(paragraph.add_run(piece[1:-1]), bold, italic, code=True)
            elif piece.startswith("*") and len(piece) > 2:
                add(piece[1:-1], bold, True)
            elif piece:
                style(paragraph.add_run(piece), bold, italic)

    def style(run, bold, italic, code=False):
        run.bold, run.italic = bold or None, italic or None
        if code:
            run.font.name = "Consolas"
        if size or code:
            run.font.size = Pt(size or 9.5)

    add(text)


def add_figure(doc, caption, path):
    with Image.open(path) as img:
        width, height = img.size
    width_cm = min(PAGE_WIDTH, MAX_HEIGHT * width / height, 11 if width == height else PAGE_WIDTH)
    picture = doc.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.keep_with_next = True  # the caption stays under its figure
    picture.add_run().add_picture(str(path), width=Cm(width_cm))
    legend = doc.add_paragraph(style="Caption")
    legend.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(legend, caption.replace(" (privée)", ""), size=9)


def add_table(doc, lines):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    rows = [rows[0]] + rows[2:]  # the second line is only |---|---|
    size = 9 if len(rows[0]) <= 5 else 7
    table = doc.add_table(len(rows), len(rows[0]), style="Light Grid Accent 1")
    for i, row in enumerate(rows):
        assert len(row) == len(rows[0]), f"table row with {len(row)} cells: {row[0]}"
        no_split = OxmlElement("w:cantSplit")  # a row is never cut by a page break
        table.rows[i]._tr.get_or_add_trPr().append(no_split)
        for j, text in enumerate(row):
            paragraph = table.cell(i, j).paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            # a short table stays on one page
            paragraph.paragraph_format.keep_with_next = len(rows) <= 10 and i < len(rows) - 1
            add_text(paragraph, text, size)
    header = OxmlElement("w:tblHeader")  # repeat the first row on every page
    table.rows[0]._tr.get_or_add_trPr().append(header)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_item(doc, indent, marker, text):
    """List item. The marker is written as text, so each numbered list restarts correctly."""
    level = indent // 2
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.7 * (level + 1))
    paragraph.paragraph_format.first_line_indent = Cm(-0.6)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(0.7 * (level + 1)))
    paragraph.add_run(("•" if marker in "-*" else marker) + "\t")
    add_text(paragraph, text)
    return paragraph


def add_cover(doc, title, author):
    for text, size, space in (("Polytechnique Sousse", 14, 0),
                              ("5e année Génie Informatique (DS)", 14, 0),
                              ("Projet semestriel 4, sujet 1", 14, 90),
                              (title, 24, 60), (f"Réalisé par : {author}", 14, 6),
                              ("Enseignante : Dr.Ing Rihab Laajili", 14, 6),
                              ("Année universitaire 2026/2027", 14, 60),
                              ("Prototype académique. Non destiné au diagnostic médical.", 11, 6),
                              ("Ce document contient des images IRM confidentielles. "
                               "Ne pas le publier.", 11, 0)):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(space)
        run = paragraph.add_run(text)
        run.font.size, run.bold = Pt(size), size == 24
    doc.add_page_break()
    heading = doc.add_paragraph()
    heading.add_run("Table des matières").bold = True
    heading.runs[0].font.size = Pt(16)
    add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
    doc.add_page_break()


def new_document():
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.5)
    section.top_margin = section.bottom_margin = Cm(2.2)
    section.different_first_page_header_footer = True  # no page number on the cover
    doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Calibri", Pt(11)
    language = OxmlElement("w:lang")  # French spelling check in Word
    language.set(qn("w:val"), "fr-FR")
    doc.styles["Normal"].element.get_or_add_rPr().append(language)
    for level in (1, 2, 3):
        doc.styles[f"Heading {level}"].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Page ")
    add_field(footer, "PAGE", "1")
    return doc


def blocks(text):
    """Join wrapped lines: yields (kind, content) for each title, figure, table, item, paragraph."""
    current = None  # paragraph or list item still being read
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        figure, item = FIGURE.match(line), ITEM.match(line)
        if not line.strip() or line.startswith(("#", "|", ">")) or figure or item:
            if current:
                yield current
            current = None
        if line.startswith("|"):
            start = i
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            yield "table", lines[start:i]
            continue
        if line.startswith("#"):
            marks, title = line.split(" ", 1)
            yield "title", (len(marks), title)
        elif figure:
            yield "figure", figure.groups()
        elif item:
            current = "item", (len(item[1]), item[2], item[3])
        elif line.strip() and not line.startswith(">"):  # the quote at the top is for GitHub only
            if current is None:
                current = "paragraph", line.strip()
            elif current[0] == "item":
                indent, marker, content = current[1]
                current = "item", (indent, marker, f"{content} {line.strip()}")
            else:
                current = "paragraph", f"{current[1]} {line.strip()}"
        i += 1
    if current:
        yield current


def build(text, author, output, figure_dir=SOURCE.parent):
    """Returns the number of figures found in the text and really inserted in the document."""
    doc, numbers = new_document(), []
    parts = list(blocks(text))
    for (kind, content), (next_kind, _) in zip(parts, parts[1:] + [("end", None)]):
        if kind == "title" and content[0] == 1:
            doc.core_properties.title, doc.core_properties.author = content[1], author
            add_cover(doc, content[1], author)
        elif kind == "title":
            doc.add_heading(content[1].replace("`", ""), content[0] - 1)
        elif kind == "figure":
            caption, number, path = content
            numbers.append(int(number))
            add_figure(doc, caption, figure_dir / path)  # stops with an error if it is missing
        elif kind == "table":
            add_table(doc, content)
        elif kind == "item":
            paragraph = add_item(doc, *content)
            # "Messages permanents :" stays with its sub-list
            paragraph.paragraph_format.keep_with_next = content[2].endswith(":")
        else:
            paragraph = doc.add_paragraph()
            add_text(paragraph, content)
            # a line that introduces a list or a table stays on the same page as its start
            paragraph.paragraph_format.keep_with_next = next_kind in ("item", "table")
    assert numbers == list(range(1, len(numbers) + 1)), f"figure numbers not in order: {numbers}"
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    return len(numbers), len(Document(output).inline_shapes)


def update_fields(path):
    """Open the file in Word (invisible) to fill the table of contents. Returns the page count."""
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible, word.DisplayAlerts = False, 0
    try:
        doc = word.Documents.Open(str(path.resolve()))
        doc.TablesOfContents(1).Update()
        lines, pages = doc.TablesOfContents(1).Range.Paragraphs.Count, doc.ComputeStatistics(2)
        doc.Close(SaveChanges=True)
        return lines, pages
    finally:
        word.Quit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--author", required=True, help="name written on the cover")
    args = parser.parse_args()
    text = SOURCE.read_text(encoding="utf-8")
    if "À COMPLÉTER" in text:
        raise SystemExit("the report still contains [À COMPLÉTER]")
    expected, inserted = build(text, args.author, OUTPUT)
    toc_lines, pages = update_fields(OUTPUT)
    print(f"{OUTPUT}: figures expected {expected}, inserted {inserted} | {pages} pages | "
          f"{toc_lines} lines in the table of contents")


if __name__ == "__main__":
    main()
