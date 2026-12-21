"""tgvt: transcribe voice messages and round videos from a Telegram Desktop chat export, offline.

    python -m tgvt run EXPORT_DIR [EXPORT_DIR ...] --out OUT_DIR
"""
import argparse
import json
import os
import sys

from . import __version__
from .asr import jobs_from, transcribe
from .export import read_export
from .render import load_jsonl, merge, write_html, write_txt


def _prepare(exports, out):
    os.makedirs(out, exist_ok=True)
    exports = [os.path.abspath(os.path.expanduser(e)) for e in exports]
    messages = []
    for e in exports:
        part = read_export(e)
        print(f"{e}: {len(part)} messages", flush=True)
        messages += part
    messages.sort(key=lambda m: m["date"])
    with open(os.path.join(out, "messages.jsonl"), "w", encoding="utf-8") as f:
        for m in messages:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    jobs = jobs_from(messages, exports)
    with open(os.path.join(out, "jobs.jsonl"), "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    v = sum(j["kind"] == "voice" for j in jobs)
    print(f"{len(messages)} messages, {v} voice messages and {len(jobs) - v} round videos to transcribe", flush=True)
    return messages, jobs


def _render(out, title):
    messages = load_jsonl(os.path.join(out, "messages.jsonl"))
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
        _, jobs = _prepare(a.exports, out)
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
