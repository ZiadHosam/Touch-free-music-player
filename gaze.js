/* Gaze tracking: highlights the part of the page the user is looking at.
   The camera is read by gaze_tracker.py, which sends points over the WebSocket. */
(() => {
  // Parts of the page that can be highlighted
  const AREAS = '.tabs,.card,.gc,.row,.btn,.note,.sts,.logo,h1,h2';
  const SNAP = 90;    // px: how far the gaze may miss an area and still count
  const DWELL = 250;  // ms the gaze must stay before the highlight moves

  document.head.insertAdjacentHTML('beforeend', `<style>
  #gzBtn{position:fixed;left:14px;bottom:14px;z-index:41;padding:10px 16px;border-radius:20px;background:#2574ff;color:#fff;font-weight:600;font-size:13px}
  @media(max-width:900px){#gzBtn{bottom:74px}}
  #gzBox{position:fixed;display:none;z-index:25;pointer-events:none;border:3px solid #ffc83d;border-radius:14px;background:#ffc83d22;box-shadow:0 0 18px #ffc83d88;transition:left .15s,top .15s,width .15s,height .15s}
  #gzCal{position:fixed;inset:0;z-index:10000;background:#0b0f17f2;color:#fff}
  #gzCal p{position:absolute;top:30%;left:10%;right:10%;text-align:center}
  #gzCal .dot{position:absolute;width:34px;height:34px;margin:-17px;border-radius:50%;background:#ffc83d;color:#000;font-weight:700}
  #gzCal .cancel{position:absolute;top:70%;left:50%;transform:translateX(-50%);color:#fff;text-decoration:underline}
  </style>`);
  document.body.insertAdjacentHTML('beforeend',
    '<button id="gzBtn" aria-pressed="false">Start gaze tracking</button><div id="gzBox"></div>');

  const btn = document.getElementById('gzBtn');
  const box = document.getElementById('gzBox');
  let ws = null, sampled = null, progress = null, on = false, point = null, seen = 0, current = null, next = null, since = 0;

  // Find the area under (or nearest to) the gaze point
  function areaAt(x, y) {
    let best = null, bestDist = SNAP, bestSize = Infinity;
    for (const el of document.querySelectorAll('#phone :is(' + AREAS + ')')) {
      const r = el.getBoundingClientRect();
      if (!r.width || !r.height) continue;
      const d = Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
      const size = r.width * r.height;
      if (d < bestDist || (d === bestDist && size < bestSize)) { best = el; bestDist = d; bestSize = size; }
    }
    return best;
  }

  function frame(now) {
    if (!on) return;
    const hit = point && now - seen < 1000 ? areaAt(point.x, point.y) : null;
    if (hit !== next) { next = hit; since = now; }
    // The app rebuilds the page on every action, so drop elements that are gone
    if (current && !current.isConnected) current = next;
    else if (now - since >= DWELL) current = next;
    if (current) {
      const r = current.getBoundingClientRect();
      Object.assign(box.style, { display: 'block', left: r.left - 6 + 'px', top: r.top - 6 + 'px',
        width: r.width + 12 + 'px', height: r.height + 12 + 'px' });
    } else box.style.display = 'none';
    requestAnimationFrame(frame);
  }

  // ---- Recording and heatmap (controls live in the dev panel) ----
  let log = [];  // [x, y, screen]
  try { log = JSON.parse(localStorage.getItem('gazeLog')) || []; } catch (e) {}
  const persist = () => { try { localStorage.setItem('gazeLog', JSON.stringify(log)); } catch (e) {} };
  addEventListener('pagehide', persist);

  document.getElementById('demo').insertAdjacentHTML('beforeend',
    '<h3>Gaze recording</h3><button id="gzHeat" aria-pressed="false">Show heatmap</button><button id="gzSave">Save CSV</button><button id="gzLoad">Load CSV</button><input type="file" id="gzFile" accept=".csv" hidden><button id="gzClear">Clear</button><p id="gzCount"></p>');
  document.body.insertAdjacentHTML('beforeend',
    '<canvas id="gzMap" style="position:fixed;inset:0;z-index:24;pointer-events:none;display:none"></canvas>');
  const $ = id => document.getElementById(id);
  let heat = false, loaded = null;  // an uploaded file is shown instead of the recording

  function record(p) {
    if (!on) return;  // nothing is recorded during calibration
    log.push([Math.round(p.x), Math.round(p.y), route]);
    if (log.length > 30000) log.shift();
  }

  // Heatmap of the screen you are on: count points per cell, then colour blue to red
  function draw() {
    $('gzCount').textContent = loaded ? loaded.length + ' points from file (Clear to go back)' : log.length + ' points recorded';
    if (!heat) return;
    const map = $('gzMap'), g = map.getContext('2d', { willReadFrequently: true });
    map.width = innerWidth;
    map.height = innerHeight;
    const cells = new Map();
    for (const [x, y, screen] of loaded || log) {
      if (screen && screen !== route) continue;  // file points have no screen
      const key = (x >> 4) + ',' + (y >> 4);
      cells.set(key, (cells.get(key) || 0) + 1);
    }
    let max = 1;
    for (const n of cells.values()) max = Math.max(max, n);
    for (const [key, n] of cells) {
      const [x, y] = key.split(',').map(v => v * 16 + 8);
      const blob = g.createRadialGradient(x, y, 0, x, y, 60);
      blob.addColorStop(0, `rgba(0,0,0,${0.5 * Math.sqrt(n / max)})`);
      blob.addColorStop(1, 'rgba(0,0,0,0)');
      g.fillStyle = blob;
      g.fillRect(x - 60, y - 60, 120, 120);
    }
    const img = g.getImageData(0, 0, map.width, map.height), d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      const a = d[i + 3];
      if (!a) continue;
      const t = a / 255;
      d[i] = 255 * Math.min(1, t * 2);
      d[i + 1] = 255 * Math.max(0, 1 - Math.abs(t - 0.5) * 2);
      d[i + 2] = 255 * Math.max(0, 1 - t * 2);
      d[i + 3] = Math.min(180, a * 1.5);
    }
    g.putImageData(img, 0, 0);
  }
  setInterval(draw, 500);

  $('gzHeat').onclick = () => {
    heat = !heat;
    $('gzMap').style.display = heat ? 'block' : 'none';
    $('gzHeat').textContent = heat ? 'Hide heatmap' : 'Show heatmap';
    $('gzHeat').setAttribute('aria-pressed', heat);
    draw();
  };
  // Two columns (X,Y), no header: the format the Heatmap notebook reads
  $('gzSave').onclick = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([log.map(p => p[0] + ',' + p[1]).join('\n')], { type: 'text/csv' }));
    a.download = 'gaze-recording.csv';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  $('gzClear').onclick = () => {
    if (loaded) loaded = null;  // closing a file keeps your own recording
    else { log = []; persist(); }
    draw();
  };
  $('gzLoad').onclick = () => $('gzFile').click();
  $('gzFile').onchange = async e => {
    const file = e.target.files[0];
    e.target.value = '';
    if (!file) return;
    const points = (await file.text()).split(/\r?\n/)
      .map(line => line.split(',').slice(0, 2).map(parseFloat))
      .filter(p => p.length === 2 && p.every(Number.isFinite));
    if (!points.length) return alert('No X,Y points found in that file.');
    loaded = points;
    if (!heat) $('gzHeat').click(); else draw();
  };

  const command = (cmd, extra) => ws.send(JSON.stringify({ type: 'gaze_cmd', cmd, ...extra }));

  // 9, 13 or 25 dots (set in Camera Settings): look, click once, and wait while the tracker records your eyes
  function calibrate() {
    return new Promise(done => {
      const cal = document.createElement('div');
      cal.id = 'gzCal';
      cal.innerHTML = '<p>Click each yellow dot and keep looking at it until it disappears.<br>Keep your head still.</p><button class="cancel">Cancel</button>';
      let stall;
      const finish = ok => { clearTimeout(stall); sampled = progress = null; cal.remove(); done(ok); };
      let busy = false;
      const spots = [];
      for (const y of [8, 50, 92]) for (const x of [6, 50, 94]) spots.push([x, y]);
      // S is the app's settings object in interface.html
      if (S.calib === 13) spots.push([28, 29], [72, 29], [28, 71], [72, 71]);
      if (S.calib === 25) {
        spots.length = 0;
        for (const y of [8, 29, 50, 71, 92]) for (const x of [6, 28, 50, 72, 94]) spots.push([x, y]);
      }
      let left = spots.length;
      for (const [x, y] of spots) {
        const dot = document.createElement('button');
        dot.className = 'dot';
        dot.style.cssText = `left:${x}%;top:${y}%`;
        dot.onclick = () => {
          if (busy) return;
          busy = true;
          dot.textContent = '4';
          // The number only drops while your eyes are being detected
          const watch = () => {
            clearTimeout(stall);
            cal.querySelector('p').textContent = 'Hold still and keep looking at the dot.';
            stall = setTimeout(() => cal.querySelector('p').textContent = 'Cannot see your eyes. Face the camera and check the lighting.', 2500);
          };
          progress = n => { dot.textContent = n; watch(); };
          watch();
          sampled = () => { clearTimeout(stall); busy = false; dot.remove(); if (!--left) { command('fit'); finish(true); } };
          command('sample', { x: x / 100, y: y / 100 });
        };
        cal.append(dot);
      }
      cal.querySelector('.cancel').onclick = () => finish(false);
      document.body.append(cal);
    });
  }

  // Connect to the server and ask the Python tracker to open the camera
  function connect() {
    return new Promise((ok, fail) => {
      ws = new WebSocket('ws://localhost:8765');
      const timer = setTimeout(() => fail(new Error('No answer from gaze_tracker.py. Check the terminal.')), 8000);
      ws.onopen = () => command('start');
      ws.onerror = () => { clearTimeout(timer); fail(new Error('WebSocket server is not running.')); };
      ws.onmessage = e => {
        const m = JSON.parse(e.data);
        if (m.type === 'gaze') { point = { x: m.x * innerWidth, y: m.y * innerHeight }; seen = performance.now(); record(point); }
        else if (m.status === 'ready') { clearTimeout(timer); ok(); }
        else if (m.status === 'no_camera') { clearTimeout(timer); fail(new Error('Python could not open the camera.')); }
        else if (m.status === 'progress' && progress) progress(m.count);
        else if (m.status === 'sampled' && sampled) sampled();
      };
    });
  }

  function stop() {
    on = false; point = current = next = null;
    persist();
    box.style.display = 'none';
    if (ws) { if (ws.readyState === 1) command('stop'); ws.close(); ws = null; }
    btn.textContent = 'Start gaze tracking';
    btn.setAttribute('aria-pressed', 'false');
  }

  btn.onclick = async () => {
    if (on) return stop();
    btn.disabled = true;
    btn.textContent = 'Starting camera...';
    try {
      await connect();
      if (await calibrate()) {
        on = true;
        btn.textContent = 'Stop gaze tracking';
        btn.setAttribute('aria-pressed', 'true');
        requestAnimationFrame(frame);
      } else stop();
    } catch (e) {
      stop();
      alert('Gaze tracking could not start: ' + e.message);
    }
    btn.disabled = false;
  };
})();
