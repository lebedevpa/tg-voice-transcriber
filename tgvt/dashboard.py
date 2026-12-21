"""Live progress page on 127.0.0.1 while transcription runs (stdlib only)."""
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

AVG_DUR = {"voice": 30.0, "round": 20.0}  # seconds, used until real numbers come in


class Progress:
    def __init__(self, out_dir):
        self.jobs_path = os.path.join(out_dir, "jobs.jsonl")
        self.tr_path = os.path.join(out_dir, "transcripts.jsonl")
        self.pid_path = os.path.join(out_dir, "asr.pid")
        self.jobs, self.jobs_mtime = [], 0
        self.done, self.off, self.audio = {}, 0, 0.0
        self.dur = {"voice": [0, 0.0], "round": [0, 0.0]}
        self.last, self.hist = [], []
        self.lock = threading.Lock()

    def _load_jobs(self):
        try:
            mt = os.path.getmtime(self.jobs_path)
        except OSError:
            return
        if mt != self.jobs_mtime:
            with open(self.jobs_path, encoding="utf-8") as f:
                self.jobs = [json.loads(line) for line in f if line.strip()]
            self.jobs_mtime = mt

    def _read_new(self):
        if not os.path.exists(self.tr_path):
            return
        with open(self.tr_path, "rb") as f:  # bytes: offsets stay exact on every OS
            f.seek(self.off)
            for line in f:
                if not line.endswith(b"\n"):
                    break
                self.off += len(line)
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                self.done[r["file"]] = r
                self.audio += r.get("dur", 0)
                d = self.dur.setdefault(r.get("kind", "voice"), [0, 0.0])
                d[0] += 1
                d[1] += r.get("dur", 0)
                if r.get("text"):
                    self.last = (self.last + [r])[-5:]

    def running(self):
        try:
            pid = int(open(self.pid_path).read().strip())
            os.kill(pid, 0)
            return True
        except (OSError, ValueError):
            return False

    def status(self):
        with self.lock:
            self._load_jobs()
            self._read_new()
            now, jobs = time.time(), self.jobs
            avg = {k: (v[1] / v[0] if v[0] else AVG_DUR.get(k, 25.0)) for k, v in self.dur.items()}
            ok = lambda j: j["file"] in self.done and self.done[j["file"]].get("fid", "") == j.get("fid", "")
            current = {(j["file"], j.get("fid", "")) for j in jobs}
            left = [j for j in jobs if not ok(j)]
            left_audio = sum(avg.get(j["kind"], 25.0) for j in left)
            self.hist = [h for h in self.hist if now - h[0] < 600] + [(now, self.audio)]
            h0 = self.hist[0]
            rate = (self.audio - h0[1]) / (now - h0[0]) if now - h0[0] > 20 and self.audio > h0[1] else None
            years = {}
            for j in jobs:
                y = years.setdefault(j["date"][:4] or "?", [0, 0])
                y[0] += 1
                y[1] += ok(j)
            kinds = {k: {"total": sum(j["kind"] == k for j in jobs), "done": sum(j["kind"] == k and ok(j) for j in jobs)} for k in ("voice", "round")}
            last = [r for r in self.last if (r["file"], r.get("fid", "")) in current]  # nothing from other chats or older files
            return {
                "total": len(jobs), "done": len(jobs) - len(left), "audio_h": round(self.audio / 3600, 2),
                "left_h": round(left_audio / 3600, 1), "rate": round(rate, 1) if rate else None,
                "eta_min": round(left_audio / rate / 60) if rate else None, "running": self.running(),
                "years": dict(sorted(years.items())), "kinds": kinds,
                "last": [{"date": r["date"].replace("T", " ")[:16], "from": r.get("from", ""), "kind": r.get("kind", ""), "text": r["text"][:240]} for r in reversed(last)],
            }


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Telegram voice transcription</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0f1115;--card:#171a21;--line:#262b36;--ink:#e8eaf0;--sub:#8a93a6;--acc:#7fb7a4;--acc2:#c9a86a}
@media(prefers-color-scheme:light){:root{--bg:#f6f7f9;--card:#fff;--line:#e3e6ec;--ink:#1b1f27;--sub:#667085;--acc:#2f7d68;--acc2:#9a6b16}}
*{box-sizing:border-box}body{margin:0 auto;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif;padding:28px;max-width:1100px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--sub);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.big{font-size:28px;font-weight:600;font-variant-numeric:tabular-nums}.lbl{color:var(--sub);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.bar{height:10px;background:var(--line);border-radius:6px;overflow:hidden;margin-top:8px}.bar i{display:block;height:100%;background:var(--acc);border-radius:6px;transition:width .6s}
.yr{display:grid;grid-template-columns:52px 1fr 110px;gap:10px;align-items:center;margin:7px 0;font-variant-numeric:tabular-nums}
.yr .bar{margin:0}.yr span:last-child{color:var(--sub);font-size:13px;text-align:right}
.q{border-top:1px solid var(--line);padding:9px 0;font-size:14px}.q:first-child{border-top:0}.q b{color:var(--acc2);font-weight:500;font-size:12px;margin-right:8px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;background:#888}.on{background:var(--acc);box-shadow:0 0 8px var(--acc)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:800px){.two{grid-template-columns:1fr}}
</style></head><body>
<h1>Voice messages and round videos</h1>
<div class="sub" id="st">loading…</div>
<div class="grid">
 <div class="card"><div class="lbl">Files done</div><div class="big" id="files">–</div><div class="bar"><i id="pbar" style="width:0"></i></div></div>
 <div class="card"><div class="lbl">Audio transcribed</div><div class="big" id="audio">–</div><div class="sub" id="left"></div></div>
 <div class="card"><div class="lbl">Speed</div><div class="big" id="rate">–</div><div class="sub">times realtime, last 10 min</div></div>
 <div class="card"><div class="lbl">Time left</div><div class="big" id="eta">–</div><div class="sub" id="kinds"></div></div>
</div>
<div class="two">
 <div class="card"><div class="lbl" style="margin-bottom:8px">By year (newest go first)</div><div id="years"></div></div>
 <div class="card"><div class="lbl" style="margin-bottom:8px">Latest transcripts</div><div id="last"></div></div>
</div>
<script>
const $=id=>document.getElementById(id), esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const hm=m=>m==null?"measuring…":(m>=60?Math.floor(m/60)+" h "+(m%60)+" min":m+" min");
async function tick(){try{const d=await (await fetch("api")).json();
 $("st").innerHTML=`<span class="dot ${d.running?"on":""}"></span>${d.running?"transcribing":(d.total&&d.done>=d.total?"finished":"not running")}`;
 $("files").textContent=`${d.done.toLocaleString()} / ${d.total.toLocaleString()}`;
 $("pbar").style.width=(100*d.done/Math.max(d.total,1)).toFixed(1)+"%";
 $("audio").textContent=d.audio_h.toFixed(1)+" h"; $("left").textContent=`about ${d.left_h} h to go`;
 $("rate").textContent=d.rate?d.rate+"×":"…"; $("eta").textContent=d.running?hm(d.eta_min):"–";
 $("kinds").textContent=`voice ${d.kinds.voice.done}/${d.kinds.voice.total}, round ${d.kinds.round.done}/${d.kinds.round.total}`;
 $("years").innerHTML=Object.entries(d.years).reverse().map(([y,[t,k]])=>`<div class="yr"><span>${esc(y)}</span><div class="bar"><i style="width:${(100*k/Math.max(t,1)).toFixed(1)}%"></i></div><span>${k} / ${t}</span></div>`).join("");
 $("last").innerHTML=d.last.map(r=>`<div class="q"><b>${esc(r.date)} · ${esc(r.from)} · ${r.kind=="voice"?"voice":"round"}</b>${esc(r.text)}</div>`).join("")||'<div class="sub">nothing yet</div>';
}catch(e){$("st").textContent="no data from the server"}}
tick(); setInterval(tick,5000);
</script></body></html>"""


def serve(out_dir, port=8795, background=False):
    prog = Progress(out_dir)
    # The page shows bits of private transcripts: a random path keeps other users of this computer out.
    base = f"/{secrets.token_urlsafe(9)}/"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == base + "api":
                body, ct = json.dumps(prog.status(), ensure_ascii=False).encode(), "application/json; charset=utf-8"
            elif path == base:
                body, ct = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"progress page: http://127.0.0.1:{port}{base}", flush=True)
    if background:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd
    httpd.serve_forever()
