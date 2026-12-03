"""
Step 2 of the pipeline: turn each PDF into retrievable pieces.

Produces three things per paper:
  - text chunks, each tagged with its section and page
  - tables, kept as raw text grids
  - figure images, rendered as PNG crops

Needs: pdfplumber, pypdfium2, pillow

Run:
    python ingest.py --data data
"""

import argparse
import collections
import json
import os
import re

import pdfplumber
import pypdfium2

# Headings we care about, in the many ways papers write them.
KNOWN_SECTIONS = [
    "abstract", "introduction", "related work", "background", "method",
    "methods", "methodology", "approach", "experiments", "experimental setup",
    "results", "evaluation", "discussion", "ablation", "conclusion",
    "limitations", "references",
]

# "4 Experiments", "4.2 Results", "IV. EXPERIMENTS"
NUMBERED_HEADING = re.compile(r"^\s*(\d+(\.\d+)*|[IVXL]+)[\.\)]?\s+([A-Z][^.]{2,60})\s*$")

# "Figure 3: ..." / "Fig. 3. ..." / "Table 2: ..."
CAPTION = re.compile(r"^\s*(figure|fig\.?|table)\s*(\d+)\s*[:.]\s*(.+)", re.IGNORECASE)


def detect_section(line):
    """If this line looks like a section heading, return a clean name."""
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return None

    match = NUMBERED_HEADING.match(stripped)
    if match:
        name = match.group(3).strip().lower()
        # A long heading with no spaces is lost word spacing, not a
        # section name -- "thewholeexperimentalresults".
        if len(name) > 25 and " " not in name:
            return None
        return name

    if stripped.lower().strip(" .:") in KNOWN_SECTIONS:
        return stripped.lower().strip(" .:")

    return None


def chunk_words(text, size=180, overlap=40):
    """Split text into overlapping word windows. Overlap keeps sentences
    from being cut in half at a boundary."""
    words = text.split()
    if not words:
        return []

    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


# "4 ", "4.2 ", "IV. " -- the numbering in front of a heading
HEADING_NUMBER = re.compile(r"^\s*(?:\d+(?:\.\d+)*|[IVXL]+)[\.\)]?\s+")


def heading_at_start(line):
    """A heading merged with body text on the same line.

    Two-column extraction often joins a heading to the sentence that
    follows it, so a full-line match misses it. Returns
    (section_name, remaining_text) so the body text on that line is kept
    rather than swallowed into the heading.

    Deliberately conservative: only a recognised section name counts,
    otherwise any numbered sentence would become a heading.
    """
    match = HEADING_NUMBER.match(line)
    if not match:
        return None

    rest = line[match.end():]
    lowered = rest.lower()

    # Longest first, so "experimental setup" wins over "experiments".
    for known in sorted(KNOWN_SECTIONS, key=len, reverse=True):
        if lowered.startswith(known):
            return known, rest[len(known):]
    return None


def join_lines(lines):
    """Join lines into a paragraph, repairing words broken across a line.

    Two-column papers hyphenate heavily. Joining naively leaves "ac-
    ronym", which is two tokens and matches neither "acronym" nor
    anything else. A trailing hyphen followed by a lowercase start is
    treated as a split word; a hyphen before a capital is left alone,
    since that is usually a real compound.
    """
    joined = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue

        if (
            joined.endswith("-")
            and len(joined) > 1
            and joined[-2].isalpha()
            and line[:1].islower()
        ):
            joined = joined[:-1] + line
        else:
            joined = f"{joined} {line}" if joined else line

    return joined


def mean_word_length(text):
    """Average characters per whitespace-separated token. English runs
    4-6; much higher means word spacing was lost in extraction."""
    words = text.split()
    return sum(len(w) for w in words) / max(len(words), 1)


def upright_only(page):
    """Drop rotated characters.

    Sideways text -- usually a landscape results table -- is extracted
    character by character in reading order of the page, not of the
    text, which comes out reversed: "F1Score" becomes "erocS1F" and
    "0.565" becomes "565.0". That is worse than missing text, because it
    enters the index as plausible-looking tokens. The table is still
    captured as a rendered image for the vision model.
    """
    return page.filter(lambda obj: obj.get("upright", True))


def gutter_x(page, bins=60, middle=(0.35, 0.65), sparseness=0.25):
    """Find the x position of the gap between two text columns.

    Bins character positions across the page width and looks for an
    unusually sparse bin in the middle third. A two-column layout leaves
    a vertical corridor there; a single-column page does not, and None is
    returned so the caller falls back to plain top-to-bottom reading.

    Compared against the median bin rather than the mean, and to a
    fraction rather than to zero, because a full-width title or caption
    often crosses the corridor and would otherwise mask it.
    """
    chars = [c for c in page.chars if c.get("upright", True)]
    if len(chars) < 150:
        return None

    width = page.width / bins
    counts = collections.Counter()
    for char in chars:
        centre = (char["x0"] + char["x1"]) / 2
        counts[int(centre // width)] += 1

    lo, hi = int(middle[0] * bins), int(middle[1] * bins)
    candidates = [(counts.get(i, 0), i) for i in range(lo, hi + 1)]
    occupied = sorted(n for n in counts.values() if n > 0)
    if not candidates or not occupied:
        return None

    count, position = min(candidates)
    median = occupied[len(occupied) // 2]
    if count > sparseness * median:
        return None                       # no clear corridor: one column

    return (position + 0.5) * width


def group_rows(words, tolerance=3):
    """Group words into rows by vertical position."""
    rows = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if rows and abs(rows[-1][0]["top"] - word["top"]) <= tolerance:
            rows[-1].append(word)
        else:
            rows.append([word])
    return rows


def row_spans_gutter(row, gutter, min_gap=15):
    """Is this row full-width, to be read straight across?

    True for a title, an abstract or a wide table. The test is the size
    of the whitespace gap at the corridor: two columns are separated by a
    wide gap, whereas a full-width line has only ordinary word spacing
    there. Testing whether a word straddles the corridor is not enough,
    because a word boundary often falls exactly on it.
    """
    words = sorted(row, key=lambda w: w["x0"])
    if len(words) < 2:
        return False

    # A word lying across the corridor settles it immediately.
    if any(w["x0"] < gutter < w["x1"] for w in words):
        return True

    # Otherwise find the gap containing the corridor and measure it.
    for left, right in zip(words, words[1:]):
        if left["x1"] <= gutter <= right["x0"]:
            return (right["x0"] - left["x1"]) < min_gap

    return False  # every word on one side of the corridor


def row_text(row):
    """Join one row's words left to right."""
    return " ".join(w["text"] for w in sorted(row, key=lambda w: w["x0"]))


def split_band(band, gutter):
    """Read a run of two-column rows as left column then right column."""
    left_rows, right_rows = [], []
    for row in band:
        left = [w for w in row if (w["x0"] + w["x1"]) / 2 < gutter]
        right = [w for w in row if (w["x0"] + w["x1"]) / 2 >= gutter]
        if left:
            left_rows.append(left)
        if right:
            right_rows.append(right)
    return [row_text(r) for r in left_rows] + [row_text(r) for r in right_rows]


def reading_order(page, gutter):
    """Put a page's rows into human reading order.

    Without this, a two-column page is read across the columns: one line
    of the left column, then one line of the right, alternating. The text
    is unreadable and its embedding meaningless.

    Rows that cross the column corridor act as separators and are read
    straight across. Runs of rows between separators are read column by
    column.
    """
    rows = group_rows(page.extract_words() or [])
    if gutter is None:
        return [row_text(r) for r in rows]

    lines, band = [], []
    for row in rows:
        if row_spans_gutter(row, gutter):
            lines += split_band(band, gutter)
            band = []
            lines.append(row_text(row))
        else:
            band.append(row)

    return lines + split_band(band, gutter)


def best_text(page):
    """Extract a page's text in reading order, repairing lost word
    spacing where it occurs.

    pdfplumber inserts a space when the gap between characters exceeds
    x_tolerance (default 3). Some fonts -- caption fonts especially --
    set glyph spacing below that, so words merge into one token. Applying
    a tighter tolerance to the whole page would split words apart
    instead, so it is used per line and kept only where it improves.
    """
    page = upright_only(page)
    lines = reading_order(page, gutter_x(page))

    repaired = []
    for text in lines:
        if mean_word_length(text) > 14:
            tighter = retokenize(text)
            if tighter and mean_word_length(tighter) < mean_word_length(text):
                text = tighter
        repaired.append(text)

    return "\n".join(repaired)


def retokenize(text):
    """Re-split a line whose word spacing was lost.

    Inserts a space before an interior capital or a digit run, which
    recovers most of "Figure3:Drawingoftherawtimeseries" -> readable
    tokens. Imperfect by nature: all-lowercase runs cannot be recovered
    this way, and those lines are filtered out at index time instead.
    """
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    spaced = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", spaced)
    spaced = re.sub(r"(?<=\d)(?=[A-Za-z])", " ", spaced)
    return spaced


def page_text_by_section(page, current="unknown"):
    """Walk a page line by line, grouping text under the current heading.

    `current` carries the section in from the previous page: a section
    runs until the next heading, which is usually pages later. Without
    this, every page with no heading on it is labelled "unknown".

    Returns ([(section_name, text), ...], section_at_end_of_page).
    """
    text = best_text(page)
    groups, buffer = [], []

    for line in text.split("\n"):
        heading, leftover = detect_section(line), None
        if not heading:
            merged = heading_at_start(line)
            if merged:
                heading, leftover = merged

        if heading:
            if buffer:
                groups.append((current, join_lines(buffer)))
                buffer = []
            current = heading
            # Body text that shared the line with the heading belongs to
            # the new section, not the old one.
            if leftover and leftover.strip():
                buffer.append(leftover.strip())
        else:
            buffer.append(line)

    if buffer:
        groups.append((current, join_lines(buffer)))
    return groups, current


def find_captions(page):
    """Find figure and table captions, with the y position of the caption.
    We need the position to know where to crop."""
    found = []
    for word_line in (page.extract_text_lines() or []):
        match = CAPTION.match(word_line["text"])
        if not match:
            continue
        kind = "table" if match.group(1).lower().startswith("table") else "figure"
        found.append(
            {
                "kind": kind,
                "number": int(match.group(2)),
                "caption": match.group(3).strip(),
                "top": word_line["top"],
                "bottom": word_line["bottom"],
            }
        )
    return found


def extract_tables(page):
    """pdfplumber's own table finder. We keep the grid as text and let the
    LLM read it later -- parsing cells properly is a project of its own."""
    grids = []
    for table in (page.extract_tables() or []):
        rows = [
            " | ".join((cell or "").replace("\n", " ").strip() for cell in row)
            for row in table
            if any(row)
        ]
        if len(rows) >= 2:
            grids.append("\n".join(rows))
    return grids


def render_region(pdf_path, page_number, box, out_png, scale=2.0):
    """Render part of a page to PNG.

    We render the region rather than pulling out embedded images, because
    plots in ML papers are usually vector graphics -- there is no embedded
    bitmap to extract.
    """
    pdf = pypdfium2.PdfDocument(pdf_path)
    page = pdf[page_number]
    image = page.render(scale=scale).to_pil()
    pdf.close()

    width, height = image.size
    left, top, right, bottom = [v * scale for v in box]
    crop = image.crop(
        (
            max(0, int(left)),
            max(0, int(top)),
            min(width, int(right)),
            min(height, int(bottom)),
        )
    )
    if crop.width < 40 or crop.height < 40:
        return None

    crop.save(out_png)
    return out_png


def caption_region(caption, page_width, page_height, span=320):
    """Guess where the thing belongs relative to its caption.
    Figures sit above their caption; tables sit below. A heuristic, and it
    will sometimes be wrong -- which is why the caption text is kept too."""
    if caption["kind"] == "figure":
        top = max(0, caption["top"] - span)
        bottom = caption["top"]
    else:
        top = caption["bottom"]
        bottom = min(page_height, caption["bottom"] + span)
    return (0, top, page_width, bottom)


def ingest_paper(paper, out_dir):
    """Everything for one PDF: chunks, tables, figure crops."""
    paper_id = paper["arxiv_id"]
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    chunks, tables, figures = [], [], []

    section_so_far = "unknown"

    with pdfplumber.open(paper["pdf_path"]) as pdf:
        for page_number, page in enumerate(pdf.pages):
            groups, section_so_far = page_text_by_section(page, section_so_far)
            for section, text in groups:
                for piece in chunk_words(text):
                    chunks.append(
                        {
                            "chunk_id": f"{paper_id}-p{page_number}-c{len(chunks)}",
                            "paper_id": paper_id,
                            "page": page_number + 1,
                            "section": section,
                            "text": piece,
                        }
                    )

            # upright_only here too: a rotated table would otherwise
            # yield a grid of reversed cells, which is worse than no
            # table at all once it reaches claim extraction.
            for grid in extract_tables(upright_only(page)):
                tables.append(
                    {
                        "table_id": f"{paper_id}-p{page_number}-t{len(tables)}",
                        "paper_id": paper_id,
                        "page": page_number + 1,
                        "grid": grid,
                    }
                )

            for caption in find_captions(page):
                box = caption_region(caption, page.width, page.height)
                name = f"{paper_id}-p{page_number}-{caption['kind']}{caption['number']}.png"
                png = render_region(
                    paper["pdf_path"], page_number, box, os.path.join(fig_dir, name)
                )
                figures.append(
                    {
                        "figure_id": name[:-4],
                        "paper_id": paper_id,
                        "page": page_number + 1,
                        "kind": caption["kind"],
                        "caption": caption["caption"],
                        "image_path": png,
                    }
                )

    return chunks, tables, figures


def ingest_all(data_dir):
    """Run over every downloaded paper and write three JSON files."""
    with open(os.path.join(data_dir, "papers.json")) as f:
        papers = json.load(f)

    all_chunks, all_tables, all_figures = [], [], []

    for paper in papers:
        try:
            chunks, tables, figures = ingest_paper(paper, data_dir)
        except Exception as error:
            print(f"  fail {paper['arxiv_id']}: {error}")
            continue

        all_chunks += chunks
        all_tables += tables
        all_figures += figures
        print(
            f"  ok   {paper['arxiv_id']}: "
            f"{len(chunks)} chunks, {len(tables)} tables, {len(figures)} figures"
        )

    for name, rows in [
        ("chunks.json", all_chunks),
        ("tables.json", all_tables),
        ("figures.json", all_figures),
    ]:
        with open(os.path.join(data_dir, name), "w") as f:
            json.dump(rows, f, indent=2)

    print(
        f"\ntotal: {len(all_chunks)} chunks, "
        f"{len(all_tables)} tables, {len(all_figures)} figures"
    )
    return all_chunks, all_tables, all_figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    args = parser.parse_args()

    ingest_all(args.data)