"""Read a Telegram Desktop chat export (HTML format) into plain message records."""
import glob
import html
import os
import re
from html.parser import HTMLParser

MEDIA_RE = re.compile(r"(voice_messages|round_video_messages|video_files|photos|files|stickers|video_messages)/")
AUDIO_KINDS = {"voice_messages": "voice", "round_video_messages": "round", "video_messages": "round"}
DATE_RE = re.compile(r"(\d\d)\.(\d\d)\.(\d{4}) (\d\d):(\d\d):(\d\d)(?: UTC([+-]\d\d):?(\d\d))?")


def _page_no(path):
    digits = re.sub(r"\D", "", os.path.basename(path))
    return int(digits) if digits else 1


def iso_date(title):
    """'16.12.2026 15:10:09 UTC+02:00' -> '2026-12-16T15:10:09+02:00'."""
    m = DATE_RE.search(title or "")
    if not m:
        return ""
    d, mo, y, h, mi, s, tzh, tzm = m.groups()
    tz = f"{tzh}:{tzm}" if tzh else ""
    return f"{y}-{mo}-{d}T{h}:{mi}:{s}{tz}"


def seconds(text):
    """'00:12' or '1:02:03' -> seconds; 0 when it is something else ('Video message', a size)."""
    m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d\d)", text.strip())
    return int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3]) if m else 0


class _Parser(HTMLParser):
    VOID = {"br", "img", "input", "meta", "link", "hr", "source"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.msgs, self.cur, self.cap, self.buf, self.capd = [], [], None, None, [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag == "br" and self.cap == "text":
            self.buf.append("\n")
            return
        if tag in self.VOID:
            return
        self.stack.append((tag, cls))
        if tag == "div" and cls.startswith("message default"):
            self.cur = {"id": a.get("id", ""), "date": "", "from": "", "text": "", "media": "", "len": 0, "fwd": False}
            self.msgs.append(self.cur)
        if self.cur is None:
            return
        nested = any("forwarded" in c or "reply_to" in c for _, c in self.stack[:-1])
        if tag == "div" and "date details" in cls and not self.cur["date"]:
            self.cur["date"] = iso_date(a.get("title", ""))
        elif tag == "div" and cls.strip() == "from_name" and not nested:
            self.cap, self.buf, self.capd = "from", [], len(self.stack)
        elif tag == "div" and cls.strip() == "text" and not nested:
            self.cap, self.buf, self.capd = "text", [], len(self.stack)
        elif tag == "div" and cls.strip() == "status details" and self.cur["media"] and not self.cur["len"]:
            self.cap, self.buf, self.capd = "len", [], len(self.stack)
        elif tag == "div" and "forwarded body" in cls:
            self.cur["fwd"] = True
        elif tag == "a" and MEDIA_RE.match(a.get("href", "")) and not self.cur["media"]:
            self.cur["media"] = a.get("href", "")

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if self.cap and len(self.stack) == self.capd:
            t = "".join(self.buf).strip()
            if self.cap == "len":
                self.cur["len"] = seconds(t)
            elif self.cap == "from":
                self.cur["from"] = t.split("\n")[0].strip()
            else:
                self.cur["text"] = t
            self.cap = None
        if self.stack:
            self.stack.pop()

    def handle_data(self, data):
        if self.cap:
            self.buf.append(data)


TITLE_RE = re.compile(r'<div class="page_header">.*?<div class="text bold">\s*(.*?)\s*</div>', re.S)


def chat_title(export_dir):
    """The chat's name from the header of the first page ('' if not found)."""
    export_dir = os.path.abspath(os.path.expanduser(export_dir))
    first = os.path.join(export_dir, "messages.html")
    if not os.path.isfile(first):
        return ""
    with open(first, encoding="utf-8", errors="replace") as f:
        m = TITLE_RE.search(f.read(200_000))
    return html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else ""


def read_export(export_dir):
    """Return messages of one export folder, oldest first.

    Each message: id, date (ISO), from, text, media (href inside the export), fwd,
    kind ('voice' / 'round' / ''), file (absolute media path or '').
    Messages that Telegram joins under one header inherit the sender.
    """
    export_dir = os.path.abspath(os.path.expanduser(export_dir))
    pages = sorted(glob.glob(os.path.join(glob.escape(export_dir), "messages*.html")), key=_page_no)
    if not pages:
        raise SystemExit(f"no messages*.html in {export_dir}: is this a Telegram Desktop HTML export?")
    root = os.path.realpath(export_dir)
    pages = [pg for pg in pages if inside(root, os.path.basename(pg))]  # no pages symlinked from elsewhere
    if not pages:
        raise SystemExit(f"the messages*.html files in {export_dir} point outside the folder")
    p = _Parser()
    for page in pages:
        with open(page, encoding="utf-8") as f:
            p.feed(f.read())
    last = ""
    for m in p.msgs:
        if m["from"]:
            last = m["from"]
        else:
            m["from"] = last
        m["text"] = re.sub(r"[ \t]+", " ", m["text"])
        folder = m["media"].split("/", 1)[0] if m["media"] else ""
        m["kind"] = AUDIO_KINDS.get(folder, "")
        m["file"] = inside(root, m["media"]) if m["media"] else ""
        if not m["file"]:
            m["kind"] = ""
    return p.msgs


def inside(root, rel):
    """Absolute path of rel under root, or '' if it points outside (../, absolute paths, symlinks out)."""
    path = os.path.normpath(os.path.join(root, rel))
    real = os.path.realpath(path)
    return path if real == root or real.startswith(root + os.sep) else ""
