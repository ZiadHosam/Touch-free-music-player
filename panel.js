/* Dev panel: one button per requirement. Uses globals from interface.html. */
(() => {
  document.querySelector('#demo summary').insertAdjacentHTML('afterend', `<div id="req">
  <h3>Project requirements</h3>
  <button data-mod="yolo">1. YOLO detection &amp; tracking (glasses)</button>
  <button data-mod="skeleton">2a. $1 actions: hand skeleton</button>
  <button data-mod="objects">2b. $1 actions: YOLO-assisted</button>
  <button data-open="login">3. Face ID sign in</button>
  <button data-mod="emotion">4. Emotion adaptive interface</button>
  <p>5. Gaze heatmap &amp; adaptive interface</p><div id="gazeSlot"></div>
  <button data-stop>Stop camera modules</button>
  <p id="reqStatus" aria-live="polite">Connecting...</p></div>`);
  document.body.insertAdjacentHTML('beforeend', '<div id="emo" hidden style="position:fixed;top:12px;left:50%;transform:translateX(-50%);z-index:50;padding:10px 18px;border-radius:20px;color:#fff;font-weight:600"></div>');

  const $id = id => document.getElementById(id);
  const say = text => $id('reqStatus').textContent = text;
  const gazeBtn = $id('gzBtn');
  const gazeOn = () => gazeBtn.getAttribute('aria-pressed') === 'true';
  let sock, running = null, stopped = null, user;
  const send = o => sock.readyState === 1 ? (sock.send(JSON.stringify(o)), true) : (say('Server not running. Start main.py.'), false);

  // Frees the webcam: stops Python modules and resolves once the server confirms
  const stopModules = () => new Promise(done => {
    stopped = done;
    if (!send({ type: 'module', action: 'stop' })) done();
  });
  function freeBrowser() {
    if (gazeOn()) gazeBtn.click();
    if (S.cam) { S.cam = false; stopStream(); render(); }
  }

  // ---- Sign-in screen (first page) ----
  document.head.insertAdjacentHTML('beforeend', `<style>
  #phone .shell.login-shell{--t:#eef3ff;--m:#9aa8c2;--l:#25304a;--c:#1b2438;color:var(--t);background:linear-gradient(155deg,#4f7cff29,transparent 34%),#0b1020}
  .login-ico{width:88px;height:88px;border-radius:50%;background:#1b2438;display:grid;place-items:center;font-size:40px;margin:0 auto 14px}
  .login-shell .btn{width:100%;padding:15px;border-radius:14px;font-weight:600;color:#fff;margin-top:10px;background:linear-gradient(135deg,#4f7cff,#2fd18b);box-shadow:0 8px 24px #0003}
  .login-shell .btn.g{background:var(--c);color:var(--t);border:1px solid var(--l);box-shadow:none}
  .face-live{display:none;width:100%;max-width:320px;aspect-ratio:4/3;object-fit:cover;transform:scaleX(-1);border-radius:16px;border:2px solid #2fd18b;margin:12px auto}
  .login-status{min-height:20px;font-size:13px;text-align:center;margin:10px 0;color:var(--m)}
  .login-name{width:100%;padding:10px 12px;border-radius:10px;border:1px solid var(--l);background:var(--c);color:var(--t);margin:6px 0}
  #req #gzBtn{position:static}
  </style>`);
  let faceStream = null, enrolling = false, loginText = 'Ready', form = { id: '1001', name: '' };
  const loginSay = text => { loginText = text; const el = $id('loginStatus'); if (el) el.textContent = text; };

  V.login = () => scr('dark login-shell', `<div class="ctr" style="display:flex;flex-direction:column;flex:1;width:100%;max-width:380px;margin:auto;justify-content:center">
  <div class="login-ico">🔐</div><h1>Face ID</h1>
  <video id="faceVideo" class="face-live" autoplay playsinline muted></video>
  <div id="faceActions" style="display:none;gap:8px"><button class="btn" data-login="capture">Capture</button><button class="btn g" data-login="cancel">Cancel</button></div>
  <button class="btn" data-login="face">Sign in</button>
  <p style="margin:18px 0 6px;color:var(--m)">New here? Pick your name, then register.</p>
  <select id="faceUser" class="login-name" aria-label="Your name">${$id('devUserSelect').innerHTML}<option value="new">+ New user…</option></select>
  <input id="faceName" class="login-name" placeholder="Type your name" maxlength="40" ${form.id === 'new' ? '' : 'hidden'}>
  <button class="btn g" data-login="enroll">Register my face</button>
  <p id="loginStatus" class="login-status" aria-live="polite">${esc(loginText)}</p>
  <button data-login="skip" style="text-decoration:underline;color:var(--m)">Continue without Face ID</button></div>`);
  function fillForm() {
    const list = $id('faceUser');
    if (!list) return;
    list.value = form.id;
    $id('faceName').value = form.name;
  }

  function showVideo() {
    const video = $id('faceVideo');
    if (!video || !faceStream) return;
    video.srcObject = faceStream;
    video.style.display = 'block';
    $id('faceActions').style.display = 'flex';
  }
  function stopFace() {
    faceStream?.getTracks().forEach(t => t.stop());
    faceStream = null;
    const video = $id('faceVideo');
    if (video) { video.style.display = 'none'; $id('faceActions').style.display = 'none'; }
  }
  async function startFace(enroll) {
    if (sock.readyState !== 1) return loginSay('Server not running. Start main.py.');
    if (enroll && form.id === 'new' && !form.name.trim()) return loginSay('Type your name first.');
    enrolling = enroll;
    freeBrowser();
    stopFace();
    await stopModules();
    try {
      faceStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
      showVideo();
      loginSay(`Look at the camera, then capture to ${enroll ? 'register your face' : 'log in'}.`);
    } catch (error) { loginSay('Camera unavailable: ' + error.message); }
  }
  function captureFace() {
    const video = $id('faceVideo');
    if (!video.videoWidth) return loginSay('Camera is still starting. Try again.');
    const c = Object.assign(document.createElement('canvas'), { width: 640, height: 480 });
    c.getContext('2d').drawImage(video, 0, 0, 640, 480);
    const image = c.toDataURL('image/jpeg', 0.85);
    loginSay(enrolling ? 'Registering face...' : 'Checking face...');
    const name = form.id === 'new' ? form.name.trim() : DEV_USERS[form.id].name;
    send(enrolling ? { type: 'face_enroll', name, image } : { type: 'face_login', image });
    stopFace();
  }
  document.addEventListener('input', e => {
    if (e.target.id === 'faceName') form.name = e.target.value;
    if (e.target.id === 'faceUser') { form.id = e.target.value; $id('faceName').hidden = form.id !== 'new'; }
  });
  document.addEventListener('click', e => {
    const action = e.target.closest('[data-login]')?.dataset.login;
    if (action === 'face' || action === 'enroll') startFace(action === 'enroll');
    else if (action === 'capture') captureFace();
    else if (action === 'cancel') { stopFace(); loginSay('Cancelled.'); }
    else if (action === 'skip') { stopFace(); go('home'); }
    else if (action === 'out') { $id('devClearUser').click(); loginSay('Ready'); go('login'); }
  });
  const settings = V.settings;
  V.settings = () => settings().replace('</div></main>', '<button class="btn g" data-login="out">Sign out</button></div></main>');

  $id('req').onclick = e => {
    const b = e.target.closest('button');
    if (!b || b === gazeBtn) return;
    e.stopPropagation();
    const { mod, open } = b.dataset;
    if (mod) {
      freeBrowser();
      if (send({ type: 'module', action: running === mod ? 'stop' : 'start', name: mod })) say('Please wait...');
    } else if (open) go(open);
    else { freeBrowser(); stopModules(); }
  };

  // Gaze needs the webcam too, so close any running module first
  gazeBtn.addEventListener('click', async e => {
    if (!running || gazeOn()) return;
    e.stopImmediatePropagation();
    await stopModules();
    gazeBtn.click();
  }, true);

  // Gesture history per user
  S.hist = [];
  const baseAct = act;
  window.act = id => {
    const before = S.hist[0];
    baseAct(id);
    if (S.hist[0] !== before && S.user) send({ type: 'history_add', id: S.user, gesture: id });
  };
  setInterval(() => {
    if (S.user === user || sock.readyState !== 1) return;
    user = S.user; S.hist = []; render();
    if (user) send({ type: 'history_get', id: user });
  }, 500);

  // Adaptive interface: colour, message and music context follow the emotion
  const MOODS = { happy: ['#d97706', 'workout'], sad: ['#2563eb', 'chill'], angry: ['#b91c1c', 'chill'], surprised: ['#7c3aed'], neutral: ['#475569', 'focus'] };
  function emotion(m) {
    const [color, context] = MOODS[m.emotion] || [];
    $id('emo').hidden = !color;
    $id('phone').style.boxShadow = color ? `0 0 40px 8px ${color}` : '';
    if (!color) return;
    $id('emo').style.background = color;
    $id('emo').textContent = `${m.emotion}: ${m.message}`;
    if (context) setCtx(context);
  }

  // The glasses panel is only visible while YOLO tracking runs
  const showHud = on => $id('glassesHUD').style.display = on ? '' : 'none';
  showHud(false);

  // The gaze button lives in the dev panel only
  $id('gazeSlot').append(gazeBtn);
  new MutationObserver(() => {
    if (route !== 'login') stopFace();
    else { fillForm(); showVideo(); }
  }).observe($id('phone'), { childList: true });

  // Keeps both dropdowns in step with the users saved on the server
  function addUser(id, name, context) {
    if (DEV_USERS[id]) return;
    DEV_USERS[id] = { name, context };
    $id('devUserSelect').add(new Option(`${name} · ID ${id} · ${context[0].toUpperCase() + context.slice(1)}`, id));
  }

  function connect() {
    sock = new WebSocket('ws://localhost:8765');
    sock.onopen = () => { say('Ready'); send({ type: 'module' }); send({ type: 'users_get' }); };
    sock.onclose = () => { showHud(false); say('Server not running. Start main.py.'); user = undefined; setTimeout(connect, 2000); };
    sock.onmessage = e => {
      const m = JSON.parse(e.data);
      if (m.type === 'module_status') {
        running = m.running;
        showHud(running === 'yolo');
        document.querySelectorAll('#req [data-mod]').forEach(b => b.style.outline = b.dataset.mod === running ? '3px solid #22c55e' : '');
        say(m.error || (running ? `Running: ${running} (click again to stop)` : 'Ready'));
        if (running !== 'emotion') emotion({});
        if (!running && stopped) { stopped(); stopped = null; }
      } else if (m.type === 'emotion') emotion(m);
      else if (m.type === 'face_result') {
        if (!m.ok) return loginSay(m.message);
        addUser(m.id, m.name, 'workout');
        form = { id: m.id, name: '' };
        $id('devUserSelect').value = m.id;
        $id('devUseUser').click();
        loginSay('Ready');
        if (route === 'login') go('home');
      } else if (m.type === 'users') {
        m.users.forEach(u => addUser(...u));
        if (route === 'login') render();
      } else if (m.type === 'history_data' && m.id === S.user) {
        S.hist = m.items.map(([g, t]) => [g, new Date(t).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })]);
        render();
      }
    };
  }
  connect();
  $id('jump').innerHTML = '';
  go('login');
})();
