"""Batch speech recognition of voice messages and round videos, local and resumable."""
import json
import os
import re
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

SR = 16000
AUDIO_EXT = re.compile(r"\.(ogg|oga|opus|mp4|m4a|mp3|wav)$", re.I)
NAME_DATE = re.compile(r"@(\d\d)-(\d\d)-(\d{4})_(\d\d)-(\d\d)-(\d\d)")

_model = None
_init_error = None


def fid(path):
    """Identity of a file's content: size and modification time. A re-export into the same folder
    reuses names like 'video (12).mp4' for other messages, so the name alone is not enough."""
    try:
        st = os.stat(path)
    except OSError:
        return ""
    return f"{st.st_size}:{int(st.st_mtime)}"


def jobs_from(messages, export_dirs, skip=()):
    """Audio jobs: every voice/round message found on disk, plus stray audio files in those folders.
    skip: files of duplicate messages from overlapping exports (already covered by another copy)."""
    jobs, seen = [], set(skip)
    from .export import inside
    for m in messages:
        if m["kind"] and m["file"] and m["file"] not in seen and os.path.exists(m["file"]):
            seen.add(m["file"])
            jobs.append({"file": m["file"], "fid": fid(m["file"]), "date": m["date"], "from": m["from"], "kind": m["kind"],
                         "len": m.get("len", 0)})
    for d in export_dirs:
        for sub, kind in (("voice_messages", "voice"), ("round_video_messages", "round"), ("video_messages", "round")):
            root = os.path.realpath(d)
            folder = os.path.join(root, sub)
            if not os.path.isdir(folder):
                continue
            for name in os.listdir(folder):
                path = inside(root, os.path.join(sub, name))
                if not path or path in seen or name.endswith("_thumb.jpg") or not AUDIO_EXT.search(name):
                    continue
                seen.add(path)
                m = NAME_DATE.search(name)
                date = f"{m[3]}-{m[2]}-{m[1]}T{m[4]}:{m[5]}:{m[6]}" if m else ""
                jobs.append({"file": path, "fid": fid(path), "date": date, "from": "", "kind": kind})
    return jobs


def repair(path):
    """Cut a half-written last line (left by a crash or power loss) so appending stays valid JSON lines."""
    if not os.path.exists(path):
        return
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            tail = data[data.rfind(b"\n") + 1 :]
            try:
                json.loads(tail)
                f.write(b"\n")  # a complete record that only lacks its newline: keep it
            except ValueError:
                f.truncate(data.rfind(b"\n") + 1)


def load_done(path):
    """{(file, fid)} of finished transcripts."""
    repair(path)
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["file"], r.get("fid", "")))
                except (ValueError, KeyError):
                    pass
    return done


def _init(model_name, model_path, threads, quant):
    global _model, _init_error
    try:
        _load(model_name, model_path, threads, quant)
    except Exception as e:  # reported by the first job, so the run stops instead of respawning workers forever
        _init_error = f"model {model_name!r} did not load: {e}"


def _load(model_name, model_path, threads, quant):
    global _model
    import onnx_asr
    import onnxruntime as ort

    ort.disable_telemetry_events()  # official Windows builds report usage events unless told not to
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    # Arenas keep freed buffers per process; with several workers they ate ~3 GB each on long files.
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    _model = onnx_asr.load_model(model_name, model_path or None, sess_options=so, quantization=quant or None)


def _decode(path):
    """Audio as float32 mono 16 kHz, or None when ffmpeg fails."""
    p = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
        capture_output=True,
    )
    if p.returncode != 0:
        return None
    raw = p.stdout
    return np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768


def pieces(a, max_s=30, min_s=15):
    """Split long audio at the quietest 100 ms between min_s and max_s, so models with a length limit keep working."""
    out, start, n, win = [], 0, len(a), SR // 10
    while n - start > max_s * SR:
        seg = np.abs(a[start + min_s * SR : start + max_s * SR])
        k = len(seg) // win
        energy = seg[: k * win].reshape(k, win).mean(1)
        cut = start + min_s * SR + int(energy.argmin()) * win + win // 2
        out.append(a[start:cut])
        start = cut
    out.append(a[start:])
    return [p for p in out if len(p) > SR // 4]


def _work(job):
    if _init_error:
        raise RuntimeError(_init_error)
    t0 = time.time()
    a = _decode(job["file"])
    if a is None or len(a) == 0:  # no samples at all: broken or cut-off file, try again next run
        return dict(job, error="ffmpeg could not read the file", t=round(time.time(), 1))
    r = dict(job, dur=round(len(a) / SR, 1), text="")
    if len(a) >= SR // 2:
        texts = _model.recognize(pieces(a), sample_rate=SR)
        if isinstance(texts, str):
            texts = [texts]
        r["text"] = " ".join(t.strip() for t in texts if t and t.strip())
    r["secs"] = round(time.time() - t0, 1)
    r["t"] = round(time.time(), 1)
    # Telegram's own length says how much audio there should be: a cut-off file still gives some text
    if job.get("len") and r["dur"] < job["len"] * 0.8 - 1:
        r["partial"] = True
    return r


def transcribe(jobs, out_path, workers=3, threads=4, model="gigaam-v2-rnnt", model_path="", quant="int8", limit=0):
    """Transcribe jobs newest first into out_path (JSON lines), skipping files already there."""
    done = load_done(out_path)
    todo = sorted((j for j in jobs if (j["file"], j.get("fid", "")) not in done), key=lambda j: j["date"], reverse=True)
    if limit:
        todo = todo[:limit]
    print(f"to do {len(todo)}, already done {len(done)}", flush=True)
    if not todo:
        return
    t0, audio, n, failed, cut = time.time(), 0.0, 0, 0, 0
    err_path = os.path.join(os.path.dirname(out_path), "errors.jsonl")
    with Pool(workers, initializer=_init, initargs=(model, model_path, threads, quant)) as pool, open(
        out_path, "a", encoding="utf-8"
    ) as out, open(err_path, "a", encoding="utf-8") as err:
        for r in pool.imap_unordered(_work, todo, chunksize=2):
            n += 1
            if "error" in r:  # not marked done: the next run tries again
                failed += 1
                err.write(json.dumps(r, ensure_ascii=False) + "\n")
                err.flush()
            else:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
                audio += r["dur"]
                if r.get("partial"):  # keep the text, but let a complete copy from another export win next time
                    cut += 1
                    err.write(json.dumps({k: r[k] for k in ("file", "fid", "date", "from", "kind", "dur", "len")}
                                         | {"error": "file is cut off"}, ensure_ascii=False) + "\n")
                    err.flush()
            if n % 50 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)}: {audio / 3600:.2f} h of audio in {el / 60:.1f} min, {audio / max(el, 1):.1f}x realtime"
                      + (f", {failed} unreadable" if failed else "") + (f", {cut} cut off" if cut else "")
                      + (" (see errors.jsonl)" if failed or cut else ""), flush=True)


if __name__ == "__main__":
    sys.exit("use: python -m tgvt")
