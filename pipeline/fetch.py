"""Download writeup markdown from Google Drive (or the portfolio's Drive proxy) into data/raw/."""
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from . import config


def http_get(url, retries=4):
    req = urllib.request.Request(url, headers={"User-Agent": "ctf-knowledge-pipeline/0.1"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            # nginx rate-limits /api/drive to 2 req/s; back off on 429/5xx
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise RuntimeError(f"GET {redact(url)} failed: {e}") from e


def redact(url):
    return re.sub(r"([?&]key=)[^&]+", r"\1REDACTED", url)


def list_url(folder_id):
    if config.DRIVE_API_KEY:
        q = urllib.parse.urlencode({"q": f"'{folder_id}' in parents and trashed = false",
                                    "fields": "files(id,name)", "key": config.DRIVE_API_KEY})
        return f"{config.DRIVE_API}?{q}"
    return f"{config.SITE}/api/drive/list/{folder_id}"


def file_url(file_id):
    if config.DRIVE_API_KEY:
        return f"{config.DRIVE_API}/{file_id}?alt=media&key={urllib.parse.quote(config.DRIVE_API_KEY)}"
    return f"{config.SITE}/api/drive/file/{file_id}"


def load_index():
    if config.INDEX_FILE:
        return json.loads(open(config.INDEX_FILE, encoding="utf-8").read())
    return json.loads(http_get(config.INDEX_URL))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def fetch(force=False, offline=False, log=print):
    """Return the list of docs (metadata) and make sure data/raw/<id>.md exists for each.

    offline=True skips the network entirely and uses the last saved docs.json + raw files.
    """
    config.RAW.mkdir(parents=True, exist_ok=True)
    meta_path = config.RAW / "_index.json"
    if offline:
        index = json.loads(meta_path.read_text())
    else:
        index = load_index()
        meta_path.write_text(json.dumps(index, indent=1))

    docs, skipped = [], []
    for ctf in index["ctfs"]:
        sid = slug(ctf["id"])
        path = config.RAW / f"{sid}.md"
        if not offline and (force or not path.exists()):
            try:
                listing = json.loads(http_get(list_url(ctf['driveFolderId'])))
            except urllib.error.HTTPError as e:
                skipped.append(f"{ctf['id']} (HTTP {e.code}: folder not shared publicly?)")
                continue
            md_files = [f for f in listing.get("files", []) if f["name"].lower().endswith(".md")]
            if not md_files:
                skipped.append(f"{ctf['id']} (no .md in folder)")
                continue
            text = "\n\n".join(
                http_get(file_url(f['id'])).decode("utf-8", "replace") for f in md_files
            )
            path.write_text(text, encoding="utf-8")
            if not config.DRIVE_API_KEY:
                time.sleep(0.6)    # the site proxy allows 2 req/s
        if not path.exists():
            skipped.append(f"{ctf['id']} (not cached)")
            continue
        text = path.read_text(encoding="utf-8")
        docs.append({
            "id": sid,
            "index_id": ctf["id"],
            "title": ctf["title"],
            "platform": ctf.get("platform", ""),
            "group": ctf.get("path", ""),
            "driveFolderId": ctf["driveFolderId"],
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "words": len(text.split()),
        })
    for s in skipped:
        log(f"  skipped: {s}")
    log(f"fetch: {len(docs)} writeups ({len(skipped)} skipped)")
    return docs
