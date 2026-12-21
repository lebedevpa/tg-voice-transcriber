"""Write the chat with transcripts: chat.txt (plain, good for search and LLMs) and chat.html (browsable)."""
import json
import os
import re

KIND_LABEL = {"voice": "voice", "round": "round video"}


def _fmt_dur(sec):
    sec = int(round(sec or 0))
    return f"{sec // 60}:{sec % 60:02d}"


def merge(messages, transcripts):
    """Attach transcript text and duration to each voice/round message."""
    from .asr import fid
    by_file = {t["file"]: t for t in transcripts}
    rows = []
    for m in messages:
        t = by_file.get(m["file"]) if m["kind"] else None
        now = fid(m["file"]) if m["file"] else ""
        if t is not None and t.get("fid") and now and t["fid"] != now:
            t = None  # the file under this name changed since it was transcribed (a deleted export is fine)
        rows.append({**m, "asr": t["text"] if t else None, "dur": t["dur"] if t else None})
    return rows


def replace_file(path, write):
    """Write through a temporary file and keep the previous version as <name>.bak."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        write(f)
    if os.path.exists(path):
        os.replace(path, path + ".bak")
    os.replace(tmp, path)


def write_txt(rows, path):
    replace_file(path, lambda f: _txt(rows, f))


def _txt(rows, f):
    for r in rows:
        head = f"{r['date'][:16].replace('T', ' ')} {r['from']}:"
        parts = []
        if r["fwd"]:
            parts.append("[forwarded]")
        if r["kind"]:
            label = KIND_LABEL[r["kind"]]
            if r["asr"] is None:
                parts.append(f"[{label}, not transcribed]")
            else:
                parts.append(f"[{label} {_fmt_dur(r['dur'])}] {r['asr'] or '(no speech)'}")
        elif r["media"]:
            parts.append(f"[{r['media'].split('/', 1)[0]}]")
        if r["text"]:
            parts.append(r["text"].replace("\n", " / "))
        f.write(head + " " + " ".join(parts) + "\n")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0f1115;--card:#171a21;--line:#262b36;--ink:#e8eaf0;--sub:#8a93a6;--acc:#7fb7a4;--a:#c9a86a;--b:#8fb3e0}
@media(prefers-color-scheme:light){:root{--bg:#f6f7f9;--card:#fff;--line:#e3e6ec;--ink:#1b1f27;--sub:#667085;--acc:#2f7d68;--a:#9a6b16;--b:#2f5f9e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 20px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;z-index:2}
header h1{font-size:16px;margin:0 12px 0 0}input,select,label{font:inherit;color:var(--ink)}
input[type=search],select{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px}input[type=search]{min-width:260px}
main{display:grid;grid-template-columns:150px 1fr;max-width:1100px;margin:0 auto}
nav{position:sticky;top:58px;align-self:start;max-height:calc(100vh - 58px);overflow:auto;padding:12px 8px;font-size:13px}
nav a{display:block;color:var(--sub);text-decoration:none;padding:2px 8px;border-radius:6px;cursor:pointer}nav a.cur,nav a:hover{background:var(--card);color:var(--ink)}
#list{padding:12px 20px 60px}.m{padding:6px 0;border-bottom:1px solid var(--line)}.h{font-size:12px;color:var(--sub)}.h b{font-weight:600}
.f0{color:var(--a)}.f1{color:var(--b)}.t{white-space:pre-wrap}.v{background:var(--card);border-left:3px solid var(--acc);padding:4px 10px;border-radius:6px;margin-top:3px}
.v .k{font-size:11px;color:var(--acc);text-transform:uppercase;letter-spacing:.04em;margin-right:6px}.sub{color:var(--sub);font-size:13px}mark{background:#c9a86a55;color:inherit}
@media(max-width:700px){main{grid-template-columns:1fr}nav{display:none}}
</style></head><body>
<header><h1>__TITLE__</h1><input type="search" id="q" placeholder="Search text and transcripts">
<select id="who"><option value="">everyone</option></select>
<label><input type="checkbox" id="vo"> voice and round only</label><span class="sub" id="cnt"></span></header>
<main><nav id="months"></nav><div id="list"></div></main>
<script>
const F=__FROM__, M=__ROWS__;
const $=id=>document.getElementById(id), esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const months=[...new Set(M.map(r=>r[0].slice(0,7)))];
F.forEach((f,i)=>$("who").insertAdjacentHTML("beforeend",`<option value="${i}">${esc(f)}</option>`));
$("months").innerHTML=months.map(m=>`<a data-m="${m}">${m}</a>`).join("");
let cur=months[months.length-1];
function hl(s,q){s=esc(s);if(!q)return s;const i=s.toLowerCase().indexOf(q);return i<0?s:s.slice(0,i)+"<mark>"+s.slice(i,i+q.length)+"</mark>"+s.slice(i+q.length)}
function row(r,q){const [d,f,t,k,a,du]=r;let h=`<div class="m"><div class="h">${d.slice(0,16).replace("T"," ")} · <b class="f${f%2}">${esc(F[f]||"")}</b></div>`;
 if(t)h+=`<div class="t">${hl(t,q)}</div>`;
 if(k)h+=`<div class="v"><span class="k">${k=="voice"?"voice":"round"} ${du!=null?Math.floor(du/60)+":"+String(Math.round(du%60)).padStart(2,"0"):""}</span>${a==null?'<span class="sub">not transcribed</span>':(a?hl(a,q):'<span class="sub">no speech</span>')}</div>`;
 return h+"</div>"}
function show(){const q=$("q").value.trim().toLowerCase(),w=$("who").value,vo=$("vo").checked;
 const ok=r=>(w===""||r[1]==w)&&(!vo||r[3]);
 let rs;if(q){rs=M.filter(r=>ok(r)&&((r[2]||"").toLowerCase().includes(q)||(r[4]||"").toLowerCase().includes(q)));
  $("cnt").textContent=rs.length+" found"+(rs.length>500?", showing the newest 500":"");rs=rs.slice(-500).reverse()}
 else{rs=M.filter(r=>r[0].startsWith(cur)&&ok(r));$("cnt").textContent=cur+": "+rs.length+" messages"}
 $("list").innerHTML=rs.map(r=>row(r,q)).join("")||'<div class="sub">nothing here</div>';
 document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("cur",!q&&a.dataset.m==cur));}
$("months").onclick=e=>{if(e.target.dataset.m){cur=e.target.dataset.m;$("q").value="";show();scrollTo(0,0)}};
["q","who","vo"].forEach(id=>$(id).addEventListener("input",show));show();
{const a=document.querySelector("nav a.cur"),n=$("months");if(a)n.scrollTop=a.offsetTop-n.clientHeight/2;}
</script></body></html>"""


def write_html(rows, path, title="Telegram chat"):
    names = []
    idx = {}
    data = []
    for r in rows:
        if r["from"] not in idx:
            idx[r["from"]] = len(names)
            names.append(r["from"])
        text = r["text"]
        if r["media"] and not r["kind"]:
            text = (f"[{r['media'].split('/', 1)[0]}] " + text).strip()
        if r["fwd"]:
            text = ("[forwarded] " + text).strip()
        data.append([r["date"], idx[r["from"]], text, r["kind"], r["asr"], r["dur"]])
    dump = lambda o: json.dumps(o, ensure_ascii=False).replace("<", "\\u003c")
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    values = {"__TITLE__": safe_title, "__FROM__": dump(names), "__ROWS__": dump(data)}
    # One pass, so a sender or message that contains a placeholder name is not substituted again.
    html = re.sub(r"__(TITLE|FROM|ROWS)__", lambda m: values[m.group(0)], PAGE)
    replace_file(path, lambda f: f.write(html))


def load_jsonl(path, strict=False):
    if not os.path.exists(path):
        return []
    rows, bad = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:  # a half-written line after a crash
                bad += 1
    if bad and strict:
        raise SystemExit(f"{path} is damaged ({bad} bad lines); run 'tgvt parse' again before rendering")
    if bad:
        print(f"warning: skipped {bad} damaged line(s) in {path}", flush=True)
    return rows
