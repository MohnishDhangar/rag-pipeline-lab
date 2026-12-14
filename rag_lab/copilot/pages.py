"""Isolated, resource-bounded extraction for reviewed, local PDFs."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


MAX_FILE = 64 << 20
MAX_PAGES = 500


def poppler(pdf, command, *, timeout=15):
    """Bound stdout with RLIMIT_FSIZE. No shell or inherited credentials."""
    worker = Path(__file__).with_name('_pdf_worker.py').resolve()
    if not 0 < pdf.stat().st_size <= MAX_FILE or timeout <= 0:
        raise ValueError('PDF too large, empty or over deadline')
    with pdf.open('rb', buffering=0) as source, tempfile.TemporaryFile() as output:
        if source.read(5) != b'%PDF-':
            raise ValueError('Expected a PDF')
        source.seek(0)
        try:
            subprocess.run([sys.executable, '-I', '-S', str(worker), *command],
                           env={'LC_ALL': 'C', 'PATH': '/usr/bin'}, cwd='/', stdin=source,
                           stdout=output, stderr=subprocess.DEVNULL, check=True,
                           timeout=min(15, timeout), close_fds=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise ValueError('Isolated PDF inspection failed or exceeded limits') from exc
        output.seek(0)
        return output.read()


def _gutter(page, *, known_columns=False):
    """Find repeated whitespace between groups of at least three prose words."""
    gaps, lines, spans = Counter(), 0, []
    for line in page.splitlines():
        if len(line.strip()) < 55 or len(re.findall(r'\w{3,}', line)) < 6:
            continue
        lines += 1
        words = list(re.finditer(r'[A-Za-z]{3,}', line))
        if len(words) < 6:
            continue
        for gap in re.finditer(' {3,}', line):
            if gap.start() >= words[2].end() and gap.end() <= words[-3].start():
                gaps.update(range(gap.start(), gap.end() + 1))
                spans.append((line, gap.start(), gap.end()))
    # A full-width table can cover most of an otherwise two-column page.
    # Keep the edition-level test strict before inspecting shorter blocks.
    minimum = 7 if known_columns else max(7, .30 * lines)
    if max(gaps.values(), default=0) < minimum:
        return []
    split = gaps.most_common(1)[0][0]
    return [(line[:a], line[b:]) for line, a, b in spans if a <= split <= b][:96]


def multicolumn(pages):
    """Require repeated prose gutters across the edition before changing order."""
    return sum(bool(_gutter(page)) for page in pages) >= max(2, .12 * len(pages))


def prefer_stream(layout, reading, stream, *, known_columns=False):
    """Use PDF stream order only for a measured reduction in column inversions.

    Compare shared unique prose anchors from the two sides of a visible gutter.
    Only the separate whitespace check can add missing word boundaries.
    """
    sides = _gutter(layout, known_columns=known_columns)
    if not sides:
        return False

    def letters(t):
        return re.sub('[^a-z]', '', t.casefold())

    a, b = letters(reading), letters(stream)
    points = []
    for line in [left for left, _ in sides] + [right for _, right in sides]:
        marker = letters(line)[:55]
        if len(marker) >= 10 and a.count(marker) == b.count(marker) == 1:
            points.append((a.index(marker), b.index(marker)))
    if len(points) < len(sides) or any(len({p[i] for p in points}) != len(points) for i in (0, 1)):
        return False

    def inversions(index):
        return sum(p[index] > q[index] for pos, p in enumerate(points) for q in points[pos+1:])

    return inversions(0) - inversions(1) >= max(3, len(points) // 4)


def spaced_stream(layout, stream):
    """Restore missing spaces using a unique literal line in the layout view.

    The PDF stream can run whole words together. Only add a word boundary
    when all non-whitespace characters agree and the same boundary occurs
    within a line in the independent layout extraction. Leave formulas alone.
    """
    positions = [i for i, c in enumerate(layout) if not c.isspace()]
    compact = ''.join(layout[i] for i in positions)
    restored = []
    for n, line in enumerate(stream.splitlines(keepends=True)):
        key = ''.join(line.split())
        if (n >= 256 or not 15 <= len(key) <= 640 or not re.search(r'[A-Za-z]{10}', line)
                or compact.count(key) != 1):
            restored.append(line)
            continue
        start = compact.index(key)
        loc = positions[start:start + len(key)]
        original = layout[loc[0]:loc[-1]+1]
        if '\n' in original or '   ' in original:
            restored.append(line)
            continue
        j = 0
        for i, c in enumerate(line):
            if not c.isspace():
                if (j and c.isalpha() and (line[i-1].isalpha() or line[i-1] in '.,)')
                        and loc[j] > loc[j-1] + 1):
                    restored.append(' ')
                j += 1
            restored.append(c)
    return ''.join(restored)


def physical_pages(pdf, *, order='layout'):
    if order not in ('layout', 'reading', 'columns', 'columns-v2'):
        raise ValueError('Invalid PDF text order')
    deadline = time.monotonic() + 120
    info = poppler(pdf, ['/usr/bin/pdfinfo', '-'])
    found = re.search(rb'^Pages:\s+(\d+)$', info, re.M)
    if not found or not 1 <= int(found[1]) <= MAX_PAGES or re.search(rb'^Encrypted:\s+yes', info, re.M):
        raise ValueError('Unsupported or oversized PDF')

    def extract(i, *options):
        page = poppler(pdf, ['/usr/bin/pdftotext', '-f', str(i), '-l', str(i), *options, '-enc', 'UTF-8', '-', '-'],
                       timeout=deadline - time.monotonic()).decode('utf-8')
        if not page.endswith('\f') or len(page) > 250_000:
            raise ValueError('Invalid physical page output')
        return page[:-1].replace('\0', ' ').replace('\r\n', '\n').replace('\r', '\n')

    pages = []
    for i in range(1, int(found[1]) + 1):
        text = extract(i, '-layout') if order == 'layout' else extract(i)
        if order in ('columns', 'columns-v2'):
            layout = extract(i, '-layout')
            known_columns = order == 'columns-v2'
            if _gutter(layout, known_columns=known_columns):
                stream = extract(i, '-raw')
                if prefer_stream(layout, text, stream, known_columns=known_columns):
                    text = spaced_stream(layout, stream)
        pages.append(text)
    if not any(p.strip() for p in pages):
        raise ValueError('No extractable evidence')
    return pages
