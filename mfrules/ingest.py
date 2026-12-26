"""Read the two SEBI PDFs and split them into clauses.

The rules are already divided into numbered clauses, so the split follows those numbers instead
of cutting every N characters. Each piece then matches something a person can look up.
"""
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf

MAX_CHARS = 1600
MASTER = "SEBI Master Circular for Mutual Funds (20 March 2026)"
REGS = "SEBI (Mutual Funds) Regulations, 2026 (amended to 10 October 2026)"
SOURCES = {
    "master": {
        "document": MASTER,
        "file": "master_circular_2026-03-20.pdf",
        "url": "https://www.sebi.gov.in/sebi_data/attachdocs/mar-2026/1774024028162.pdf",
        "pages": (8, 334),  # chapters 1 to 22; the annexures and reporting forms after them are left out
    },
    "regs": {
        "document": REGS,
        "file": "regulations_2026-10-10.pdf",
        "url": "https://www.sebi.gov.in/sebi_data/attachdocs/oct-2026/1792659909505.pdf",
        "pages": (1, 88),
    },
}
PAGE_FURNITURE = re.compile(r"^(Page \d+ of \d+|Master Circular for Mutual Funds as on.*|Back to Index)$")
SUB_ITEM = re.compile(r"^\((?:\d+[A-Z]?|[a-z]{1,2}|[ivxIVX]+)\)")


def clean(text):
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def footnote_markers(page):
    """Table text comes back with footnote numbers stuck to words: map "Fund41" to "Fund"."""
    found = {}
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for before, span in zip(line["spans"], line["spans"][1:]):
                word = before["text"].split()[-1:] if not before["text"].endswith(" ") else []
                if word and span["size"] <= 9 < before["size"] and span["text"].strip().isdigit():
                    found[word[0] + span["text"].strip()] = word[0]
    return found


def page_rows(page):
    """Rows of (text, is_bold, x) in reading order, without footnotes, headers or page numbers."""
    items = []
    # "lines_strict" follows only drawn borders; the default splits cells at shaded backgrounds.
    tables = [t for t in page.find_tables(strategy="lines_strict").tables if t.row_count > 1 and t.col_count > 1]
    boxes = [pymupdf.Rect(t.bbox) for t in tables]
    markers = footnote_markers(page) if tables else {}
    for table, box in zip(tables, boxes):
        for n, row in enumerate(table.extract()):
            cells = [clean(c) for c in row if c and clean(c)]
            for joined, word in markers.items():
                cells = [c.replace(joined, word) for c in cells]
            if cells:
                items.append((box.y0 + n / 1000, box.x0, " | ".join(cells), False))
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            # Footnotes and their markers are set at 8pt or less; body text is 10pt or more.
            spans = [s for s in line["spans"] if s["size"] > 9 and s["text"].strip()]
            text = clean("".join(s["text"] if s in spans or not s["text"].strip() else " " for s in line["spans"]))
            centre = pymupdf.Point((line["bbox"][0] + line["bbox"][2]) / 2, (line["bbox"][1] + line["bbox"][3]) / 2)
            if not spans or PAGE_FURNITURE.match(text) or any(centre in b for b in boxes):
                continue
            items.append((line["bbox"][1], spans[0]["bbox"][0], text, bool(spans[0]["flags"] & 16)))
    items.sort()
    rows = []
    for y, x, text, bold in items:
        # A clause number and its text are separate lines in the PDF at the same height.
        if rows and abs(rows[-1]["y"] - y) < 3 and " | " not in text:
            row = rows[-1]
            row["parts"].append((x, text, bold))
        else:
            rows.append({"y": y, "parts": [(x, text, bold)]})
    out = []
    for row in rows:
        parts = sorted(row["parts"])
        out.append((clean(" ".join(p[1] for p in parts)), parts[0][2], parts[0][0]))
    return out


def split_master(rows):
    """rows: (page, text, bold, x). Yields clauses numbered chapter.section.clause."""
    chapter_no, chapter, section, clause = 0, "", "", None
    for page, text, bold, x in rows:
        m = re.match(r"^CHAPTER (\d+): ?(.+)", text)
        if m and int(m[1]) == chapter_no + 1:
            chapter_no, chapter, section = int(m[1]), m[2].strip().title(), ""
            if clause:
                yield clause
            clause = None
            continue
        m = re.match(r"^(\d+)((?:\.\d+)+)\.? +(.*)", text)
        if m and int(m[1]) == chapter_no and x < 150:
            number, rest = m[1] + m[2], m[3]
            if clause:
                yield clause
            if number.count(".") == 1:
                section = rest.strip(" :")
            clause = {"number": number, "chapter": chapter, "section": section, "page": page, "rows": [(page, rest)]}
        elif clause:
            clause["rows"].append((page, text))
        elif chapter and bold:
            chapter += " " + text.title()  # a chapter title that wraps onto a second line
    if clause:
        yield clause


def split_regs(rows):
    """Yields one clause per regulation, then one per schedule."""
    number, chapter, clause, want_title = 0, "", None, False
    for page, text, bold, x in rows:
        m = re.match(r"^(\d+)([A-Z]?)\. *(.*)", text)
        if re.match(r"^CHAPTER [IVXL]+", text, re.I) and bold:
            chapter, want_title = "", True
        elif want_title and bold and not m:
            chapter = clean(chapter + " " + text).title()
        elif re.match(r"^(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH) SCHEDULE", text, re.I) and bold:
            if clause:
                yield clause
            name = " ".join(text.split()[:2]).title()
            clause = {"number": name, "chapter": "Schedules", "section": name, "page": page, "rows": [(page, text)]}
            chapter = "Schedules"
        elif m and bold and chapter != "Schedules" and int(m[1]) == number + 1:
            if clause:
                yield clause
            number, want_title = int(m[1]), False
            section = re.split(r":|\(1\)", m[3])[0].strip()
            clause = {"number": m[1], "chapter": chapter, "section": section, "page": page, "rows": [(page, m[3])]}
        elif clause:
            clause["rows"].append((page, text))
    if clause:
        yield clause


def pieces(rows):
    """Cut a long clause into parts, at a sub-item such as (a) or (2) where there is one."""
    part, size = [], 0
    for page, text in rows:
        full = size + len(text) > MAX_CHARS
        if part and (full or (size > MAX_CHARS * 0.6 and SUB_ITEM.match(text))):
            yield part
            part, size = [], 0
        part.append((page, text))
        size += len(text) + 1
    if part:
        yield part


def make_chunks(key, clauses):
    source = SOURCES[key]
    for clause in clauses:
        rows = [(p, t) for p, t in clause["rows"] if t]
        # A section heading with nothing under it has no rule in it.
        if clean(" ".join(t for _, t in rows)).strip(" :") == clause["section"]:
            continue
        name = clause["number"]
        label = f"para {name}" if key == "master" else (name if "Schedule" in name else f"regulation {name}")
        first = rows[0][1].strip(" :")
        # A short opening line such as "Debt Schemes" is a sub-heading, so every part keeps it.
        extra = first if len(rows) > 1 and len(first) < 40 and not first.lower().startswith(clause["section"].lower()) else ""
        parts = list(pieces(rows))
        for n, part in enumerate(parts, start=1):
            yield {
                "id": f"{key}:{name}" + (f"#{n}" if len(parts) > 1 else ""),
                "clause": f"{key}:{name}",
                "document": source["document"],
                "label": label + (f" (part {n} of {len(parts)})" if len(parts) > 1 else ""),
                "heading": " > ".join(h for h in (clause["chapter"], clause["section"], extra) if h),
                "page": part[0][0],
                "url": f"{source['url']}#page={part[0][0]}",
                "text": "\n".join(t for _, t in part),
            }


def read_pages(job):
    path, numbers = job
    pdf = pymupdf.open(path)
    return [(n, text, bold, x) for n in numbers for text, bold, x in page_rows(pdf[n - 1])]


def read_pdf(key, folder):
    """Finding tables is slow, so pages are shared out between processor cores."""
    first, last = SOURCES[key]["pages"]
    path = str(Path(folder) / SOURCES[key]["file"])
    jobs = [(path, list(range(n, min(n + 12, last + 1)))) for n in range(first, last + 1, 12)]
    with ProcessPoolExecutor() as pool:
        return [row for rows in pool.map(read_pages, jobs) for row in rows]


def build(pdf_folder, out_file):
    chunks = []
    for key, split in (("regs", split_regs), ("master", split_master)):
        chunks += make_chunks(key, split(read_pdf(key, pdf_folder)))
    ids = [c["id"] for c in chunks]
    repeated = {i for i in ids if ids.count(i) > 1}
    if repeated:
        raise ValueError(f"clause numbers found twice: {sorted(repeated)[:10]}")
    with open(out_file, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return chunks


if __name__ == "__main__":
    made = build("data/pdf", "data/index/chunks.jsonl")
    print(len(made), "chunks")
