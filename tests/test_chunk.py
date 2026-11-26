from pipeline.chunk import chunk_doc, parse_sections

DOC = {"id": "room", "title": "Room - TryHackMe Write-up"}


def test_hash_lines_in_code_are_not_headings():
    md = "# Room\n## Recon\ntext\n```bash\n# not a heading\nnmap -sV x\n```\n## Exploit\nmore"
    secs = parse_sections(md)
    assert [s for s, _ in secs] == ["Recon", "Exploit"]
    assert "# not a heading" in secs[0][1]


def test_heading_path_and_images_stripped():
    md = "# Room\n## Web\n### LFI\nsee ![shot](a.png) [link](http://x)\n"
    (path, body), = parse_sections(md)
    assert path == "Web > LFI"
    assert "png" not in body and "link" in body


def test_long_code_blocks_truncated():
    md = "## Scan\n```\n" + "\n".join(f"line{i}" for i in range(50)) + "\n```\n"
    body = parse_sections(md)[0][1]
    assert "line11" in body and "line12" not in body and "[...]" in body


def test_tiny_sections_merge_and_recap_flag():
    words = " ".join(["word"] * 50)
    md = f"## A\nshort\n## B\n{words}\n## Summary\n{words}\n"
    chunks = chunk_doc(DOC, md)
    assert len(chunks) == 2
    assert chunks[0]["section"] == "B" and "short" in chunks[0]["body"]   # A merged into B
    assert chunks[1]["recap"] is True and chunks[0]["recap"] is False
    assert chunks[0]["text"].startswith(DOC["title"]) and DOC["title"] not in chunks[0]["cluster_text"]


def test_big_sections_are_windowed():
    md = "## Big\n" + " ".join(f"w{i}" for i in range(700))
    chunks = chunk_doc(DOC, md)
    assert len(chunks) >= 3 and all(c["words"] <= 300 for c in chunks)
