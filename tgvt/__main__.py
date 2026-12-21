"""tgvt: transcribe voice messages and round videos from a Telegram Desktop chat export, offline.

    python -m tgvt run EXPORT_DIR [EXPORT_DIR ...] --out OUT_DIR
"""
import argparse
import json
import os
import sys

from . import __version__
from .asr import fid, jobs_from, transcribe
from .export import chat_title, read_export
from .render import load_jsonl, merge, write_html, write_txt


def _private_dir(out):
    os.makedirs(out, mode=0o700, exist_ok=True)  # transcripts are the whole conversation
    try:
        os.chmod(out, 0o700)
    except OSError:
        pass


def _read_meta(out):
    try:
        with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _has_transcripts(out):
    tr = os.path.join(out, "transcripts.jsonl")
    return os.path.exists(tr) and os.path.getsize(tr) > 0


def _failed(out):
    """{(file, fid)} that ffmpeg could not read or that were cut off on earlier runs (errors.jsonl)."""
    bad = set()
    try:
        with open(os.path.join(out, "errors.jsonl"), encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    bad.add((r["file"], r.get("fid", "")))
                except (ValueError, KeyError):
                    pass
    except OSError:
        pass
    return bad


def _prepare(exports, out, check=None):
    """Read the exports, check the folder may take them, then write messages.jsonl and jobs.jsonl.
    check(chat) runs before anything is written (the model check of 'run')."""
    _private_dir(out)
    exports = list(dict.fromkeys(os.path.abspath(os.path.expanduser(e)) for e in exports))  # the same folder twice counts once
    titles = {chat_title(e) for e in exports}
    if len(titles) > 1:
        sys.exit(f"these exports are of different chats ({', '.join(sorted(titles))}); run them with separate --out folders")
    chat = titles.pop() if titles else ""
    old = _read_meta(out).get("chat")
    if old is not None and old != chat and _has_transcripts(out):
        sys.exit(f"{out} already holds transcripts of the chat {old!r}; use another --out for {chat!r}")
    failed = _failed(out)
    usable = lambda m: bool(m["file"]) and os.path.exists(m["file"]) and (m["file"], fid(m["file"])) not in failed
    by_key, plain, dupes = {}, [], set()
    for e in exports:
        part = read_export(e)
        print(f"{e}: {len(part)} messages", flush=True)
        for m in part:
            if not m["id"]:
                plain.append(m)
                continue
            key = (m["id"], m["date"])  # overlapping exports of one chat repeat id and date
            old = by_key.get(key)
            if old is None:
                by_key[key] = m
                continue
            # keep the copy whose audio is on disk and readable (a stalled export may lack or break the file)
            keep, drop = (m, old) if usable(m) and not usable(old) else (old, m)
            by_key[key] = keep
            if drop["file"] and drop["file"] != keep["file"]:
                dupes.add(drop["file"])
    messages = sorted(plain + list(by_key.values()), key=lambda m: m["date"])
    if check:
        check(chat)
    with open(os.path.join(out, "messages.jsonl"), "w", encoding="utf-8") as f:
        for m in messages:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    jobs = jobs_from(messages, exports, dupes)
    with open(os.path.join(out, "jobs.jsonl"), "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    v = sum(j["kind"] == "voice" for j in jobs)
    print(f"{len(messages)} messages, {v} voice messages and {len(jobs) - v} round videos to transcribe", flush=True)
    return messages, jobs, chat


MODEL_KEYS = ("model", "quant", "model_path")


def _check_model(out, model, quant, model_path, chat):
    """Refuse to mix transcripts of different models in one output folder; then record model and chat."""
    meta = {"model": model, "quant": quant,
            "model_path": os.path.abspath(os.path.expanduser(model_path)) if model_path else "", "chat": chat}
    old = _read_meta(out)
    if old and _has_transcripts(out) and {k: old.get(k, "") for k in MODEL_KEYS} != {k: meta[k] for k in MODEL_KEYS}:
        sys.exit(f"{out} already has transcripts made with another model ({old.get('model')}); use another --out")
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def _render(out, title):
    if not os.path.exists(os.path.join(out, "messages.jsonl")):
        sys.exit(f"no messages.jsonl in {out}: run 'tgvt run' or 'tgvt parse' first")
    messages = load_jsonl(os.path.join(out, "messages.jsonl"), strict=True)
    if not messages:
        sys.exit(f"messages.jsonl in {out} is empty: run 'tgvt parse' again")
    rows = merge(messages, load_jsonl(os.path.join(out, "transcripts.jsonl")))
    write_txt(rows, os.path.join(out, "chat.txt"))
    write_html(rows, os.path.join(out, "chat.html"), title)
    print(f"wrote {os.path.join(out, 'chat.html')} and chat.txt", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tgvt", description="Offline transcripts of Telegram voice messages and round videos.")
    ap.add_argument("--version", action="version", version=f"tgvt {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, exports=True):
        if exports:
            p.add_argument("exports", nargs="+", help="Telegram Desktop export folder(s) with messages*.html")
        p.add_argument("--out", default="tgvt-out", help="output folder (default: ./tgvt-out)")

    r = sub.add_parser("run", help="parse, transcribe with a live progress page, then write chat.html and chat.txt")
    common(r)
    r.add_argument("--model", default="gigaam-v2-rnnt", help="onnx-asr model name (default: gigaam-v2-rnnt, Russian)")
    r.add_argument("--model-path", default="", help="local folder with the model files (otherwise downloaded once)")
    r.add_argument("--quant", default="int8", help="int8 (default, less memory) or none")
    r.add_argument("--workers", type=int, default=max(1, min(3, (os.cpu_count() or 2) // 4)), help="parallel processes")
    r.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // max(1, min(3, (os.cpu_count() or 2) // 4))), help="threads per process")
    r.add_argument("--port", type=int, default=8795, help="progress page port on 127.0.0.1 (0 = no page)")
    r.add_argument("--limit", type=int, default=0, help="only the newest N files (for a quick test)")
    r.add_argument("--title", default="Telegram chat", help="title of chat.html")

    p = sub.add_parser("parse", help="only read the export(s) into messages.jsonl and jobs.jsonl")
    common(p)
    d = sub.add_parser("dashboard", help="only the progress page for an output folder")
    common(d, exports=False)
    d.add_argument("--port", type=int, default=8795)
    w = sub.add_parser("render", help="only (re)write chat.html and chat.txt from an output folder")
    common(w, exports=False)
    w.add_argument("--title", default="Telegram chat")

    a = ap.parse_args(argv)
    out = os.path.abspath(os.path.expanduser(a.out))

    if a.cmd == "parse":
        _prepare(a.exports, out)
    elif a.cmd == "dashboard":
        from .dashboard import serve
        serve(out, a.port)
    elif a.cmd == "render":
        _render(out, a.title)
    elif a.cmd == "run":
        quant = "" if a.quant == "none" else a.quant
        _, jobs, chat = _prepare(a.exports, out, check=lambda chat: _check_model(out, a.model, quant, a.model_path, chat))
        if a.port:
            from .dashboard import serve
            serve(out, a.port, background=True)
        pid = os.path.join(out, "asr.pid")
        with open(pid, "w") as f:
            f.write(str(os.getpid()))
        try:
            transcribe(jobs, os.path.join(out, "transcripts.jsonl"), a.workers, a.threads, a.model, a.model_path,
                       "" if a.quant == "none" else a.quant, a.limit)
        except KeyboardInterrupt:
            print("\nstopped; run the same command again to continue where it left off", flush=True)
        finally:
            os.remove(pid)
        _render(out, a.title)


if __name__ == "__main__":
    sys.exit(main())
