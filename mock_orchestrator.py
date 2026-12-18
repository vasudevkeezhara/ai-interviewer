"""
mock_orchestrator.py

Temporary receiver so you can test each module before the real
orchestrator exists. It prints what modules POST AND shows the
live text in your browser.

Install:  pip install fastapi uvicorn
Run:      python mock_orchestrator.py
Open:     http://127.0.0.1:8000        (live captions page)
          http://127.0.0.1:8000/docs   (all endpoints)
"""

import time

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
import uvicorn

app = FastAPI()

state = {
    "live_text": "",          # text of the answer being spoken right now
    "likely_final": False,    # True = "sentence looks finished, think now"
    "turn_id": 0,
    "finals": [],             # finished answers
    "status": "waiting",
    "status_message": "Waiting for the STT module...",
    "mic_level": 0.0,
    "ai_speaking": False,
    "status_time": 0.0,
    "barge_in_time": 0.0,
}


# ------------------------------------------------------------ receivers
@app.post("/modules/status")
async def module_status(request: Request):
    data = await request.json()
    print(f"[STATUS] {data.get('module')} -> {data.get('status')}: "
          f"{data.get('message')}")
    state["status"] = data.get("status", "")
    state["status_message"] = data.get("message", "")
    state["mic_level"] = data.get("mic_level", state["mic_level"])
    state["ai_speaking"] = data.get("ai_speaking", False)
    state["status_time"] = time.time()
    return {"received": True}


@app.post("/modules/stt/partial")
async def stt_partial(request: Request):
    data = await request.json()
    tag = "THINK-NOW (likely final)" if data.get("likely_final") else "partial"
    print(f"[PARTIAL turn {data.get('turn_id')}] {tag}: {data.get('text')}")
    state["live_text"] = data.get("text", "")
    state["likely_final"] = bool(data.get("likely_final"))
    state["turn_id"] = data.get("turn_id", 0)
    return {"received": True}


@app.post("/modules/stt/transcript")
async def stt_transcript(request: Request):
    data = await request.json()
    print(f"[FINAL   turn {data.get('turn_id')}] {data.get('text')}  "
          f"(delay {data.get('processing_seconds')}s, "
          f"{data.get('words_per_minute')} wpm)")
    state["finals"].append({
        "turn_id": data.get("turn_id"),
        "text": data.get("text", ""),
        "delay": data.get("processing_seconds"),
        "wpm": data.get("words_per_minute"),
    })
    state["live_text"] = ""
    state["likely_final"] = False
    return {"received": True}


@app.post("/modules/stt/event")
async def stt_event(request: Request):
    data = await request.json()
    print(f"[EVENT] {data.get('event')} (turn {data.get('turn_id')}) "
          f"-> stop the avatar and its audio now!")
    if data.get("event") == "barge_in":
        state["barge_in_time"] = time.time()
    return {"received": True}


# ------------------------------------------------------------ live page
@app.get("/live-state")
def live_state():
    return {**state,
            "status_age": time.time() - state["status_time"] if state["status_time"] else None,
            "barge_in_age": time.time() - state["barge_in_time"] if state["barge_in_time"] else None}


PAGE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live speech-to-text</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 30px auto; padding: 0 16px;
         background: #0f172a; color: #e2e8f0; }
  h1 { font-size: 20px; margin-bottom: 4px; }
  .badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; }
  .working { background: #166534; } .ready { background: #166534; } .starting { background: #854d0e; }
  .error { background: #991b1b; } .stopped, .offline, .waiting { background: #475569; }
  .card { background: #1e293b; border-radius: 12px; padding: 18px; margin-top: 16px; }
  .label { font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: #94a3b8; margin-bottom: 8px; }
  #live { font-size: 26px; line-height: 1.4; min-height: 74px; }
  #live.think { color: #fbbf24; }
  #live.empty { color: #64748b; }
  .final { padding: 10px 0; border-bottom: 1px solid #334155; }
  .final:last-child { border-bottom: none; }
  .meta { font-size: 12px; color: #94a3b8; margin-top: 4px; }
  #meter { height: 8px; background: #334155; border-radius: 4px; overflow: hidden; margin-top: 10px; }
  #bar { height: 100%; width: 0%; background: #22c55e; transition: width .2s; }
  #barge { display: none; background: #b91c1c; padding: 8px 14px; border-radius: 8px; margin-top: 16px; font-weight: 600; }
</style>
</head>
<body>
  <h1>Live speech-to-text</h1>
  <span id="badge" class="badge waiting">waiting</span>
  <span id="msg" style="margin-left:8px;color:#94a3b8;font-size:14px"></span>
  <div id="meter"><div id="bar"></div></div>

  <div id="barge">Barge-in: the person interrupted the AI</div>

  <div class="card">
    <div class="label">Speaking now (live)</div>
    <div id="live" class="empty">Start speaking...</div>
  </div>

  <div class="card">
    <div class="label">Finished answers</div>
    <div id="finals"><span style="color:#64748b">Nothing yet.</span></div>
  </div>

<script>
async function refresh() {
  let s;
  try { s = await (await fetch('/live-state')).json(); } catch (e) { return; }

  let status = s.status;
  if (s.status_age !== null && s.status_age > 12 && status !== 'stopped') status = 'offline';
  const badge = document.getElementById('badge');
  badge.className = 'badge ' + status;
  badge.textContent = status;
  document.getElementById('msg').textContent =
    status === 'offline' ? 'no message from the module for 12 s' : s.status_message;
  document.getElementById('bar').style.width = Math.min(100, s.mic_level * 1500) + '%';

  const live = document.getElementById('live');
  if (s.live_text) {
    live.textContent = s.live_text;
    live.className = s.likely_final ? 'think' : '';
  } else {
    live.textContent = 'Start speaking...';
    live.className = 'empty';
  }

  document.getElementById('barge').style.display =
    (s.barge_in_age !== null && s.barge_in_age < 3) ? 'block' : 'none';

  const box = document.getElementById('finals');
  if (s.finals.length && box.dataset.count != s.finals.length) {
    box.dataset.count = s.finals.length;
    box.textContent = '';
    s.finals.slice().reverse().forEach(f => {
      const d = document.createElement('div');
      d.className = 'final';
      const t = document.createElement('div');
      t.textContent = f.text;
      const m = document.createElement('div');
      m.className = 'meta';
      m.textContent = 'Turn ' + f.turn_id + ' | delay ' + f.delay + ' s | ' + f.wpm + ' words/min';
      d.append(t, m);
      box.appendChild(d);
    });
  }
}
setInterval(refresh, 400);
refresh();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


if __name__ == "__main__":
    print("Live captions page: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)