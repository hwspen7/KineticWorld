"""Optional localhost preview of archived native geometry."""

from __future__ import annotations
import io, json, math, socket, threading
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from PIL import Image
import numpy as np
from kineticworld.export import results as e

MODES = {"atlas": "Atlas", "replay": "Evolution", "layers": "Dynamics", "rgb": "Drive"}
WIDTHS = (640, 960, 1280, 1920, 3840)


def checked_camera(c):
    if c is None:
        return None
    if not isinstance(c, dict):
        raise ValueError("Invalid camera")
    target = np.asarray(c["target"], float)
    d, yaw, pitch = map(float, (c["distance"], c["yaw"], c["pitch"]))
    if (
        target.shape != (3,)
        or not np.isfinite(target).all()
        or abs(target).max() > 1e7
        or not all(map(math.isfinite, (d, yaw, pitch)))
        or not 0.3 <= d <= 1e6
        or not -math.pi / 2 <= pitch <= math.pi / 2
    ):
        raise ValueError("Invalid camera range")
    return {"target": target.tolist(), "distance": d, "yaw": yaw % (2 * math.pi), "pitch": pitch}


class Preview:
    def __init__(self, root, engine=None):
        if engine is None:
            from kineticworld.export import scene_renderer as engine
        self.root = Path(root).resolve()
        self.engine = engine
        self.renderer = None
        self.scenes = {}
        for folder in sorted(self.root.iterdir()):
            p = folder / "export_manifest.json"
            if folder.name.startswith(".") or not p.is_file() or folder.is_symlink():
                continue
            m = json.loads(p.read_text(encoding="utf-8"))
            if m.get("status") == "complete" and (folder / "world/ticks").is_dir():
                self.scenes[folder.name] = folder
        e.check(self.scenes, "No locally archived worlds")
        self.scene = None
        self.world = None
        self.atlas = None
        self.heading = None
        self.fits = {}
        self.colored = None
        self.color_key = None

    def select(self, scene):
        if scene not in self.scenes:
            raise ValueError("Unknown scene")
        if scene == self.scene:
            return
        if self.world is not None:
            for n in ("snapshot", "movers"):
                f = getattr(self.world, n, None)
                if hasattr(f, "cache_clear"):
                    f.cache_clear()
        if self.renderer is not None:
            self.renderer.cache.clear()
        world = self.engine.World(self.scenes[scene] / "world")
        self.scene = scene
        self.world = world
        self.atlas = None
        self.heading = None
        self.fits = {}
        self.colored = None
        self.color_key = None

    def meta(self, scene, mode):
        if mode not in MODES:
            raise ValueError("Unknown mode")
        self.select(scene)
        ticks = self.world.valid_ticks
        t0 = ticks[0].ns
        return {
            "scene": scene,
            "mode": mode,
            "label": MODES[mode],
            "times": [(t.ns - t0) / 1e9 for t in ticks],
            "ticks": [t.idx for t in ticks],
        }

    def frame(self, scene, mode, index, width, camera):
        self.select(scene)
        if (
            mode not in MODES
            or type(index) is not int
            or not 0 <= index < len(self.world.valid_ticks)
            or width not in WIDTHS
        ):
            raise ValueError("Invalid view request")
        camera = checked_camera(camera)
        if self.renderer is None:
            self.renderer = self.engine.Renderer("native")
        world = self.world
        engine = self.engine
        tick = world.valid_ticks[index]
        h = width * 9 // 16
        if self.heading is None:
            raw = world.final()
            self.heading = e.map_heading(raw.xyz, world.route)
            if mode != "atlas":
                world._final = None
            del raw
        if mode == "atlas":
            if self.atlas is None:
                raw = world.final()
                ground = float(np.median(world.route[:, 2]))
                self.atlas, self.lo, self.hi, self.colors = e.height_colors(raw, ground, engine)
                self.fits["atlas"] = e.fit_map_camera(
                    raw.xyz, world.route, self.heading, engine, True
                )
                world._final = None
                del raw
            parts = [self.atlas]
            default = self.fits["atlas"]
            ck = "final"
        else:
            if self.atlas is not None:
                self.atlas = None
                self.renderer.cache.clear()
            s, ck = world.static_at(tick)
            d = world.movers(tick.idx)
            if mode == "replay":
                if ck not in self.fits:
                    self.fits[ck] = e.fit_map_camera(
                        s.xyz, [tick.pose[:3, 3]], self.heading, engine
                    )
                default = self.fits[ck]
                parts = [s, d]
                # Causal transition only: camera glides between already observed checkpoints.
                position = world.snapshot_ids.index(ck)
                if camera is None and position > 0 and ck in world.by_idx:
                    prior = world.snapshot_ids[position - 1]
                    elapsed = (tick.ns - world.by_idx[ck].ns) / 1e9
                    if elapsed < 0.7:
                        if prior not in self.fits:
                            previous = world.snapshot(prior)
                            self.fits[prior] = e.fit_map_camera(
                                previous.xyz, [], self.heading, engine
                            )
                        f = max(0.0, min(1.0, elapsed / 0.7))
                        f = f * f * (3 - 2 * f)
                        default = e.blend_camera(self.fits[prior], default, f)
                        default["distance"] = max(
                            default["distance"], self.fits[ck]["distance"] * 0.80
                        )
            else:
                T = engine.chase(tick, angle=0.28, distance=18, height=9)
                direction = -T[:3, 2]
                right = T[:3, 0]
                default = {
                    "target": (T[:3, 3] + T[:3, 2] * 25).tolist(),
                    "distance": 25.0,
                    "yaw": math.atan2(right[1], right[0]),
                    "pitch": math.asin(float(np.clip(direction[2], -1, 1))),
                }
                if mode == "layers":
                    if self.color_key != ck:
                        self.colored = e.layer_color(s, engine, False)
                        self.color_key = ck
                    parts = [self.colored, e.layer_color(d, engine, True)]
                else:
                    parts = [s, d]
        chosen = camera or default
        rgb, _ = self.renderer.render(
            parts,
            e.camera_matrix(chosen, engine),
            width,
            h,
            diagnostic=mode != "rgb",
            ground=float(tick.pose[2, 3] - 0.33),
        )
        im = Image.fromarray(rgb, "RGB")
        if mode == "atlas":
            e.atlas_legend(im, self.lo, self.hi, self.colors)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=94, subsampling=0)
        return buf.getvalue(), chosen


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>World preview</title><style>
*{box-sizing:border-box}body{background:#0b0b0b;color:#eee;margin:0;height:100dvh;display:flex;flex-direction:column;font:14px system-ui}header,footer{display:flex;gap:12px;align-items:center;padding:12px 18px;background:#171717}header a{color:#eee;text-decoration:none}header span{flex:1}button,select{background:#252525;color:white;border:1px solid #444;padding:7px 12px;border-radius:5px;cursor:pointer}button:disabled{opacity:.45}main{flex:1;min-height:0;display:grid;place-items:center;overflow:hidden;position:relative;touch-action:none;cursor:grab}main:active{cursor:grabbing}img{max-height:100%;width:100%;height:100%;object-fit:contain;pointer-events:none;min-height:0}#hint{position:absolute;bottom:12px;background:#111c;padding:5px 9px;border-radius:4px;color:#ddd;font-size:12px;pointer-events:none}#status{position:absolute;top:10px;right:10px;max-width:calc(100% - 20px);display:flex;align-items:center;gap:9px;color:#eee;background:#171717e8;padding:8px 11px;border-radius:5px;overflow-wrap:anywhere;z-index:2}#status button{flex:none}#status:not([hidden]){cursor:auto}#timeline{flex:1;accent-color:#eee;min-width:30px}#time{font-variant-numeric:tabular-nums;white-space:nowrap}[hidden]{display:none!important}@media(max-width:650px){header,footer{flex-wrap:wrap;padding:8px;gap:6px}#hint{font-size:10px}}
</style></head><body><header><a href="/">← Results</a><span id="title"></span><select id="quality" aria-label="Paused resolution"><option value="1280">720p</option><option value="1920" selected>1080p</option><option value="3840">4K</option></select><button id="reset">Reset camera</button><button id="full" aria-label="Fullscreen">⛶</button></header><main id="view"><img id="picture" draggable="false" alt="Native world rendering"><div id="status" role="status"><span id="message">Loading world…</span><button id="retry" hidden>Retry</button></div><div id="hint">Drag to orbit · Right / Shift drag to pan · Scroll to zoom</div></main><footer id="controls"><button id="play" aria-label="Play / pause">▶</button><input id="timeline" aria-label="Recorded timeline" type="range" min="0" max="0" value="0"><span id="time">0.00 s</span><button id="follow">Auto framing: on</button></footer>
<script>
'use strict';
const $=id=>document.getElementById(id),q=new URLSearchParams(location.search),scene=q.get('scene'),mode=q.get('mode');
let meta,idx=0,playing=false,manual=false,camera=null,shownCamera=null,drag=null,busy=false,pending=false,serial=0,timer=0,lastUrl=null,startWall=0,startTime=0,requestedWidth=0;
const clone=c=>JSON.parse(JSON.stringify(c));
function status(message='',retry=false){$('message').textContent=message;$('retry').hidden=!retry;$('status').hidden=!message;}
function reportError(error){
 playing=false;pending=false;clearTimeout(timer);label();
 const msg=error instanceof TypeError?'Viewer disconnected. Keep the local preview running, then retry.':String(error.message||error).slice(0,400);
 status(msg,true);
}
$('status').onpointerdown=e=>e.stopPropagation();$('status').onpointermove=e=>e.stopPropagation();
$('status').addEventListener('wheel',e=>e.stopPropagation(),{passive:true});
function label(){if(!meta)return;$('timeline').value=idx;$('time').textContent=meta.times[idx].toFixed(2)+' s';$('play').textContent=playing?'Ⅱ':'▶';$('follow').textContent=manual?'Auto framing: off':'Auto framing: on';}
function schedule(low=false){if(!meta)return;if(playing&&meta){updateClock();label();}requestedWidth=low?960:Number($('quality').value);serial++;pending=true;if(!$('retry').hidden)status('Rendering…');if(!busy)render();}
async function render(){if(busy||!meta||!pending)return;busy=true;pending=false;const n=serial,index=idx,width=requestedWidth,cam=manual&&camera?clone(camera):null;let url=null;
 try{const r=await fetch('/api/frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scene,mode,index,width,camera:cam})});if(!r.ok)throw Error(await r.text());const c=JSON.parse(r.headers.get('X-Camera'));const blob=await r.blob();url=URL.createObjectURL(blob);const pre=new Image();pre.src=url;await pre.decode();
 // Keep the last complete image until the new frame has been decoded. Never clear the viewport.
 if(n===serial||playing||drag||index===idx){const old=lastUrl;$('picture').src=url;lastUrl=url;shownCamera=c;url=null;if(old)URL.revokeObjectURL(old);status();}
 
 }catch(e){reportError(e);}
 finally{if(url)URL.revokeObjectURL(url);busy=false;if(pending)render();else if(playing)timer=setTimeout(advance,0);}}
function updateClock(){let target=startTime+(performance.now()-startWall)/1000;if(target>=meta.times.at(-1)+.05){idx=0;startTime=0;startWall=performance.now();return;}while(idx+1<meta.times.length&&meta.times[idx+1]<=target)idx++;}
function advance(){if(!playing||!meta)return;const before=idx;updateClock();if(before===idx){timer=setTimeout(advance,20);return;}label();schedule(true);}
function toggle(){if(!meta||mode==='atlas')return;playing=!playing;clearTimeout(timer);if(playing){if(idx===meta.times.length-1)idx=0;startWall=performance.now();startTime=meta.times[idx];schedule(true);}else schedule(false);label();}
function takeCamera(){if(!manual){if(!shownCamera)return false;camera=clone(shownCamera);manual=true;label();}return Boolean(camera);}
function settle(){clearTimeout(timer);if(playing){schedule(true);}else schedule(false);}
$('play').onclick=toggle;$('timeline').oninput=()=>{playing=false;clearTimeout(timer);idx=Number($('timeline').value);label();schedule(true);};$('timeline').onchange=()=>schedule(false);
$('quality').onchange=()=>schedule(playing);$('reset').onclick=$('follow').onclick=()=>{manual=false;camera=null;label();schedule(playing);};$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
const view=$('view');view.oncontextmenu=e=>e.preventDefault();view.onpointerdown=e=>{if(!takeCamera())return;view.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,pan:e.button===2||e.shiftKey};};
view.onpointermove=e=>{if(!drag)return;let dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;const c=camera,a=c.yaw,p=c.pitch;
 if(drag.pan){const k=c.distance*.0016,r=[Math.cos(a),Math.sin(a),0],u=[Math.sin(a)*Math.sin(p),-Math.cos(a)*Math.sin(p),-Math.cos(p)];c.target=c.target.map((v,i)=>v+(-dx*r[i]-dy*u[i])*k);}
 else{c.yaw-=dx*.006;c.pitch=Math.max(-1.55,Math.min(Math.PI/2,c.pitch+dy*.006));}schedule(true);};
view.onpointerup=view.onpointercancel=()=>{if(drag){drag=null;settle();}};
let wheelTimer;view.addEventListener('wheel',e=>{e.preventDefault();if(!takeCamera())return;camera.distance=Math.max(.5,Math.min(1e5,camera.distance*Math.exp(e.deltaY*.001)));schedule(true);clearTimeout(wheelTimer);wheelTimer=setTimeout(settle,160);},{passive:false});
document.addEventListener('keydown',e=>{if(e.target.matches('input,select,button'))return;if(e.code==='Space'){e.preventDefault();toggle();}if(e.key==='r')$('reset').click();if(meta&&mode!=='atlas'&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();playing=false;idx=Math.max(0,Math.min(meta.times.length-1,idx+(e.key==='ArrowRight'?1:-1)));label();schedule(false);}});
let loadingMeta=false;
async function loadMeta(){
 if(loadingMeta)return;loadingMeta=true;status('Loading world…');
 try{const r=await fetch('/api/meta?'+new URLSearchParams({scene,mode}),{cache:'no-store'});if(!r.ok)throw Error(await r.text());meta=await r.json();$('title').textContent=meta.scene.replaceAll('_',' ')+' / '+meta.label;$('timeline').max=meta.times.length-1;$('controls').hidden=mode==='atlas';idx=mode==='atlas'?meta.times.length-1:0;label();schedule(false);}catch(e){reportError(e);}finally{loadingMeta=false;}
}
$('retry').onclick=()=>{if(meta){status('Rendering…');schedule(false);}else loadMeta();};
loadMeta();
</script></body></html>"""


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, address):
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, address)


def make_server(root, port=8767, engine=None):
    root = Path(root).resolve()
    e.check(root.is_dir(), "Export directory missing")
    model = Preview(root, engine)
    lock = threading.Lock()
    e.preview(root)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def log_message(self, fmt, *args):
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def reply(self, raw, ctype, status=200, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def error(self, exc):
            self.reply(
                str(exc).encode("utf-8"),
                "text/plain; charset=utf-8",
                400 if isinstance(exc, (ValueError, KeyError)) else 500,
            )

        def do_GET(self):
            q = urlparse(self.path)
            try:
                if q.path in ("/", "/index.html"):
                    raw = (
                        (root / "index.html")
                        .read_text(encoding="utf-8")
                        .replace("http://127.0.0.1:8767/view?", "/view?")
                    )
                    self.reply(raw.encode(), "text/html; charset=utf-8")
                elif q.path == "/view":
                    self.reply(PAGE.encode(), "text/html; charset=utf-8")
                elif q.path == "/api/meta":
                    a = parse_qs(q.query)
                    with lock:
                        result = model.meta(a["scene"][0], a["mode"][0])
                    self.reply(json.dumps(result).encode(), "application/json")
                elif q.path == "/favicon.ico":
                    self.reply(b"", "image/x-icon", 204)
                else:
                    from urllib.parse import unquote

                    parts = unquote(q.path).strip("/").split("/")
                    allowed = {name + ext for name in e.LABELS for ext in (".png", ".mp4")}
                    if len(parts) != 2 or parts[0] not in model.scenes or parts[1] not in allowed:
                        self.reply(b"Not found", "text/plain", 404)
                        return
                    self.media(model.scenes[parts[0]] / parts[1])
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:
                self.error(exc)

        def media(self, path):
            if not path.is_file():
                self.reply(b"Not found", "text/plain", 404)
                return
            size = path.stat().st_size
            start, end = 0, size - 1
            status = 200
            r = self.headers.get("Range")
            if r:
                import re

                m = re.fullmatch(r"bytes=(\d*)-(\d*)", r)
                if not m:
                    raise ValueError("Unsupported range")
                if m[1]:
                    start = int(m[1])
                    end = min(end, int(m[2])) if m[2] else end
                elif m[2]:
                    start = max(0, size - int(m[2]))
                else:
                    raise ValueError("Empty range")
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4" if path.suffix == ".mp4" else "image/png")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining:
                    b = f.read(min(1024 * 1024, remaining))
                    if not b:
                        break
                    self.wfile.write(b)
                    remaining -= len(b)

        def do_POST(self):
            try:
                if self.path != "/api/frame":
                    self.reply(b"Not found", "text/plain", 404)
                    return
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 16384:
                    raise ValueError("Invalid request size")
                a = json.loads(self.rfile.read(n))
                with lock:
                    raw, cam = model.frame(
                        a["scene"], a["mode"], a["index"], a["width"], a.get("camera")
                    )
                self.reply(
                    raw, "image/jpeg", headers={"X-Camera": json.dumps(cam, separators=(",", ":"))}
                )
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:
                self.error(exc)

    return LocalServer(("127.0.0.1", port), Handler)


def serve(root, port=8767, engine=None, open_browser=False):
    server = make_server(root, port, engine)
    print(f"PREVIEW: http://127.0.0.1:{server.server_port}/ | Ctrl+C to stop", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
