"""Live page for the demo: everything that comes in through the gateway, shown in the browser as it happens.

demo.py writes state.json (and live.png, the picture being received) into the run folder after every packet;
this module serves that folder on http://127.0.0.1 only (nothing leaves the laptop) and the page asks for
state.json every second, so it updates without reloading: pictures appear piece by piece while they arrive,
detections and the gateway's status show in an event feed, and every finished picture gets a card with all
its details.
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


# What the camera runs in the default build (sender_demo_nn), shown on each card next to the laptop's verdict.
CAMERA_MODEL = "ESP32 on-board model (96×96 grey, 4 quarters + whole frame)"

class LiveState:
    """What the page shows. Written to state.json by write()."""

    def __init__(self, out: Path):
        self.out = out
        self.events: deque = deque(maxlen=500)
        self.gateway = {"state": "starting", "since": time.time()}
        self.packets = 0
        self.bad = 0
        self.last_rx: float | None = None
        self.online_since: float | None = None
        self.live: dict | None = None  # the picture being received now
        self.live_version = 0
        self._lock = threading.Lock()

    def event(self, kind: str, text: str, t: float | None = None) -> None:
        self.events.appendleft({"t": t or time.time(), "kind": kind, "text": text})

    def set_gateway(self, state: str) -> None:
        if state != self.gateway["state"]:
            self.gateway = {"state": state, "since": time.time()}
            self.event("gateway", {"receiving": "Gateway connected: receiving",
                                   "lost": "Gateway lost: reconnecting",
                                   "replay": "Rehearsal: playing back a recording"}.get(state, f"Gateway: {state}"))

    def write(self, cards: list[dict], people: int, signal: str, model: str | None) -> None:
        data = {"now": time.time(), "gateway": self.gateway, "packets": self.packets, "bad": self.bad,
                "last_rx": self.last_rx, "online_since": self.online_since, "signal": signal, "people": people,
                "model": model, "live": self.live, "live_version": self.live_version, "events": list(self.events),
                "cards": cards, "camera_model": CAMERA_MODEL}
        with self._lock:  # the packet loop and the status thread both write
            tmp = self.out / "state.json.tmp"
            tmp.write_text(json.dumps(data, default=str), encoding="utf8")
            os.replace(tmp, self.out / "state.json")  # the page never reads a half-written file


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):  # no request lines in the demo terminal
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve(folder: Path, port: int = 8765) -> str:
    """Serves folder on 127.0.0.1 in a background thread. Returns the page's URL."""
    (folder / "live.html").write_text(PAGE, encoding="utf8")
    handler = functools.partial(_Quiet, directory=str(folder))
    for p in range(port, port + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), handler)
            break
        except OSError:  # port in use (an earlier demo still open): try the next
            continue
    else:
        raise OSError("no free port for the live page")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{p}/live.html"


def open_page(url: str) -> None:
    """Safari on a Mac (as asked for the demo), the default browser elsewhere."""
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["open", "-a", "Safari", url])
            return
        except OSError:
            pass
    webbrowser.open(url)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LoRa SAR ground station: live</title>
<style>
:root{--bg:#f6f7f9;--fg:#14171c;--mut:#5d6573;--card:#fff;--line:#e3e6eb;--ok:#137a3c;--warn:#a15c00;--bad:#b3261e;--acc:#1f5fbf}
@media (prefers-color-scheme:dark){:root{--bg:#101215;--fg:#e8eaed;--mut:#9aa0a6;--card:#1a1d21;--line:#2b2f35;--ok:#4cc27a;--warn:#e0a040;--bad:#f28b82;--acc:#6aa0ff}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 -apple-system,system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:16px 24px;border-bottom:1px solid var(--line);display:flex;gap:22px;align-items:baseline;flex-wrap:wrap}
h1{font-size:18px;margin:0 8px 0 0;font-weight:650}.stat{color:var(--mut)}.stat b{color:var(--fg);font-weight:650}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:0}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:20px;padding:20px 24px}
@media (max-width:900px){.layout{grid-template-columns:1fr}}
h2{font-size:14px;margin:0 0 10px;color:var(--mut);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:20px}
.now{display:flex;gap:16px;align-items:flex-start}.now img{width:180px;image-rendering:pixelated;background:#808080;border-radius:6px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin:8px 0}.bar i{display:block;height:100%;background:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.card img{width:100%;display:block;image-rendering:pixelated;background:#808080}
.meta{padding:10px 12px;display:grid;gap:3px}.t{font-weight:650}.m{color:var(--mut);font-size:13px}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.lvl{font-size:12px;font-weight:600;padding:1px 7px;border-radius:999px;margin-left:6px}
.possible{color:var(--warn);border:1px solid var(--warn)}.likely{color:var(--ok);border:1px solid var(--ok)}
.sw{display:inline-block;width:11px;height:11px;border-radius:3px;vertical-align:-1px;margin-right:5px;border:1px solid var(--line)}
.log{position:sticky;top:20px;align-self:start;margin:0;height:calc(100vh - 40px);display:flex;flex-direction:column}
@media (max-width:900px){.log{position:static;height:auto;max-height:80vh}}
.feed{list-style:none;margin:0;padding:0;flex:1;min-height:0;overflow:auto;overflow-wrap:anywhere}.feed li{padding:6px 0;border-bottom:1px solid var(--line);font-size:13px}
.feed .tm{color:var(--mut);font-variant-numeric:tabular-nums;margin-right:6px}
.k{font-size:11px;font-weight:650;padding:0 5px;border-radius:4px;margin-right:6px;border:1px solid var(--line)}
.empty{color:var(--mut);padding:30px 0}
.checks{display:grid;grid-template-columns:1fr 1fr;border-bottom:1px solid var(--line)}
.chk{padding:8px 12px;display:grid;gap:2px;align-content:start}.chk+.chk{border-left:1px solid var(--line)}
.chk .who{font-size:11px;font-weight:650;text-transform:uppercase;letter-spacing:.04em;color:var(--mut)}
.chk .v{font-weight:700;font-size:15px}.chk .s{font-size:12px;color:var(--mut)}
.agree{padding:6px 12px;font-size:13px;font-weight:600;border-bottom:1px solid var(--line)}
.agree.ok{background:color-mix(in srgb,var(--ok) 12%,transparent)}.agree.warn{background:color-mix(in srgb,var(--warn) 14%,transparent)}
.agree.m{background:transparent}
.sub{font-size:13px;color:var(--mut);margin:-4px 0 10px}
</style></head><body>
<header><h1>Search &amp; rescue over LoRa: live</h1>
<span class="stat"><span id="gdot" class="dot"></span><b id="gstate">starting</b></span>
<span class="stat">last packet <b id="last">-</b></span><span class="stat">packets <b id="packets">0</b></span>
<span class="stat">bad <b id="bad">0</b></span><span class="stat">pictures <b id="pics">0</b></span>
<span class="stat">people <b id="people">0</b></span><span class="stat">signal <b id="signal">-</b></span>
<span class="stat">laptop check <b id="model">-</b></span></header>
<div class="layout"><div>
<div class="panel"><h2>Receiving now</h2><div id="now" class="empty">No picture on the way.</div></div>
<h2>Pictures received</h2><div class="sub">Newest first, in the same order as the log. Times are when the picture finished arriving.</div><div id="cards" class="grid"></div><div id="nocards" class="empty">Waiting for the first picture...</div>
</div><div class="panel log"><h2>What came in</h2><ul id="feed" class="feed"></ul></div></div>
<script>
const $=id=>document.getElementById(id);
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e}
function hms(t){if(!t)return"-";const d=new Date(t*1000);return d.toLocaleTimeString([], {hour12:false})+"."+String(d.getMilliseconds()).padStart(3,"0").slice(0,1)}
function ago(t){if(!t)return"-";const s=Date.now()/1000-t;return s<60?s.toFixed(0)+" s ago":Math.floor(s/60)+" min ago"}
let shown=0,shownLog="",lastLive=-1,state=null;
function line(parent,cls,text){parent.appendChild(el("span",cls||"m",text))}
function card(c){
  const d=el("div","card"),img=el("img");img.src=c.file;img.alt="person "+c.track;d.appendChild(img);
  // Two verdicts side by side: what the camera's model decided on the drone, and what the laptop's model says.
  const ck=el("div","checks"),cam=el("div","chk"),lap=el("div","chk");
  cam.appendChild(el("span","who","Camera model"));
  const lv=c.level>=2?"likely person":c.level?"possible person":"sent";
  cam.appendChild(el("span","v "+(c.level>=2?"ok":"warn"),lv+(c.cam_score!=null?" · "+Math.round(c.cam_score*100)+"%":"")));
  cam.appendChild(el("span","s",(state&&state.camera_model)||"ESP32 on-board model"));
  if(c.why)cam.appendChild(el("span","s","Rule: "+c.why));
  lap.appendChild(el("span","who","Laptop model"));
  if(c.ground_conf!=null){
    lap.appendChild(el("span","v "+(c.check_ok?"ok":"bad"),(c.check_ok?"person":"not a person")+" · "+Math.round(c.ground_conf*100)+"%"));
    lap.appendChild(el("span","s",(c.laptop_model||"laptop model")+(c.cutoff!=null?", person from "+Math.round(c.cutoff*100)+"%":"")));
  }else{lap.appendChild(el("span","v","not checked"));lap.appendChild(el("span","s","no laptop model loaded"))}
  ck.appendChild(cam);ck.appendChild(lap);d.appendChild(ck);
  if(c.ground_conf!=null){
    const a=c.check_ok?["ok","Both say person"]:["warn","Laptop disagrees: camera sent it, laptop sees no person"];
    d.appendChild(el("div","agree "+a[0],a[1]))}
  const m=el("div","meta"),t=el("span","t","Person "+c.track+" · arrived "+(c.time||""));
  m.appendChild(t);
  const desc=el("span","m");if(c.rgb){const s=el("span","sw");s.style.background=c.rgb;desc.appendChild(s)}
  desc.appendChild(document.createTextNode(c.desc||"no description"));m.appendChild(desc);
  if(c.pos)line(m,"m","Position "+c.pos+" from the drone's start");
  line(m,"m",c.w+"×"+c.h+" px, "+c.bytes+" bytes, quality "+c.q+", "+c.n+" pieces");
  line(m,c.missing&&c.missing.length?"warn":"ok",c.missing&&c.missing.length?c.missing.length+" piece(s) lost":"complete");
  if(c.signal)line(m,"m","Signal "+c.signal);
  const tm=[];if(c.on_air!=null)tm.push(c.on_air.toFixed(1)+" s on air");
  if(c.after_seen!=null)tm.push(c.after_seen.toFixed(1)+" s after first report");if(tm.length)line(m,"m",tm.join(", "));
  if(c.taken_to_done!=null)line(m,"m","Taken "+c.taken+", here "+c.taken_to_done.toFixed(1)+" s later");
  d.appendChild(m);return d}
function render(s){
  state=s;const g=s.gateway.state,age=s.last_rx?Date.now()/1000-s.last_rx:null;
  let txt=g==="receiving"?(age!=null&&age>30?"receiving (quiet)":"receiving"):g==="lost"?"gateway lost":g==="replay"?"rehearsal":"connecting";
  $("gstate").textContent=txt;$("gdot").style.background=g==="lost"?"var(--bad)":(g==="receiving"||g==="replay")&&(age==null||age<30)?"var(--ok)":"var(--warn)";
  $("last").textContent=ago(s.last_rx);$("packets").textContent=s.packets;$("bad").textContent=s.bad;
  $("pics").textContent=s.cards.length;$("people").textContent=s.people;$("signal").textContent=s.signal||"-";$("model").textContent=s.model||"off";
  const now=$("now");
  if(s.live&&s.live_version!==lastLive){lastLive=s.live_version;now.className="now";now.textContent="";
    const img=el("img");img.src="live.png?v="+s.live_version;now.appendChild(img);const info=el("div");
    info.appendChild(el("div","t","Person "+s.live.track+": "+s.live.got+" of "+s.live.n+" pieces"));
    const bar=el("div","bar"),fill=el("i");fill.style.width=(100*s.live.got/Math.max(1,s.live.n))+"%";bar.appendChild(fill);info.appendChild(bar);
    info.appendChild(el("div","m",s.live.w+"×"+s.live.h+" px, quality "+s.live.q+(s.live.why?" · sent because "+s.live.why:"")));
    info.appendChild(el("div","m","started "+hms(s.live.since)));now.appendChild(info)}
  else if(!s.live&&lastLive!==-2){lastLive=-2;now.className="empty";now.textContent="No picture on the way."}
  if(s.cards.length!==shown){const box=$("cards");box.textContent="";const order=s.cards.slice().reverse();  // newest first, like the log
    for(const c of order)box.appendChild(card(c));shown=s.cards.length}
  $("nocards").style.display=s.cards.length?"none":"block";
  // Redrawn only when something new came in, and a reader who scrolled down keeps their place.
  const ev=s.events.slice().sort((a,b)=>b.t-a.t),sig=ev.length+"|"+(ev[0]?ev[0].t+ev[0].text:"")+"|"+(s.events[0]?s.events[0].text:"");
  if(sig===shownLog)return;shownLog=sig;
  const f=$("feed"),top=f.scrollTop,h=f.scrollHeight;f.textContent="";for(const e of ev){const li=el("li");li.appendChild(el("span","tm",hms(e.t)));
    li.appendChild(el("span","k",e.kind));li.appendChild(document.createTextNode(e.text));f.appendChild(li)}
  f.scrollTop=top>5?top+f.scrollHeight-h:0}
async function tick(){try{const r=await fetch("state.json?t="+Date.now(),{cache:"no-store"});if(r.ok)render(await r.json())}catch(e){}
  if(state)$("last").textContent=ago(state.last_rx)}
tick();setInterval(tick,1000);
</script></body></html>"""
