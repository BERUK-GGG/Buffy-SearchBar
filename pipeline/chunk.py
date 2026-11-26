"""Markdown -> heading-based chunks (notebook 01, "heading" scheme)."""
import re

from . import config

FENCE = re.compile(r"^\s*(```|~~~)")
HEAD = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")
IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


def parse_sections(md):
    """-> [(section_path, body)]. '#' lines inside code fences are not headings; H1 (title) is not in the path."""
    sections, path, buf = [], [], []
    in_code, code_lines = False, 0

    def flush():
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(buf)).strip()
        if body:
            sections.append((" > ".join(h for lvl, h in path if lvl > 1), body))
        buf.clear()

    for line in md.splitlines():
        if FENCE.match(line):
            in_code, code_lines = not in_code, 0
            continue
        if in_code:
            code_lines += 1
            if code_lines <= config.MAX_CODE_LINES:
                buf.append(line)
            elif code_lines == config.MAX_CODE_LINES + 1:
                buf.append("[...]")
            continue
        m = HEAD.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path = [(l, h) for l, h in path if l < level] + [(level, m.group(2).strip("* "))]
            continue
        buf.append(LINK.sub(r"\1", IMG.sub("", line)))
    flush()
    return sections


def _windows(words, size, overlap):
    step = size - overlap
    for i in range(0, max(len(words) - overlap, 1), step):
        yield words[i:i + size]


def _make(doc, n, section, body):
    return {
        "chunk_id": f"{doc['id']}#{n}",
        "doc_id": doc["id"],
        "section": section,
        # `text` is embedded for search (title gives context); `cluster_text` omits the title,
        # otherwise chunks cluster by writeup instead of by technique (notebook 03 lesson).
        "text": f"{doc['title']}\n{section}\n\n{body}" if section else f"{doc['title']}\n\n{body}",
        "cluster_text": f"{section}\n\n{body}" if section else body,
        "body": body,
        "words": len(body.split()),
        "recap": bool(config.RECAP_SECTION.search(section)),
    }


def chunk_doc(doc, md):
    out, pend_sec, pend_body = [], [], []

    def emit(sec, body):
        words = body.split()
        if len(words) <= config.MAX_WORDS:
            out.append(_make(doc, len(out), sec, body))
        else:
            for w in _windows(words, config.MAX_WORDS, config.OVERLAP):
                out.append(_make(doc, len(out), sec, " ".join(w)))

    for sec, body in parse_sections(md):
        pend_sec.append(sec)
        pend_body.append(body)
        if sum(len(b.split()) for b in pend_body) >= config.MIN_WORDS:
            emit(pend_sec[-1], "\n\n".join(pend_body))   # merged tiny sections keep the last heading
            pend_sec, pend_body = [], []
    if pend_body:
        emit(pend_sec[-1], "\n\n".join(pend_body))
    return out


def chunk_all(docs, log=print):
    chunks = []
    for d in docs:
        chunks += chunk_doc(d, (config.RAW / f"{d['id']}.md").read_text(encoding="utf-8"))
    log(f"chunk: {len(chunks)} chunks ({sum(c['recap'] for c in chunks)} recap sections excluded from clustering)")
    return chunks
