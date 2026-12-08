/* Shared page shell for the BCI crown portal: sign-in, the header's app
 * links and user button, the dialog, and the JSON helper. Every page loads
 * this first and calls Shell.init('<app id>').
 */
'use strict';

const $ = (id) => document.getElementById(id);
function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, (c) => (
    {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
}
function pct(p) { return p == null ? '–' : `${Math.round(p * 100)}%`; }

/* Series colors, the same in every app (also in shell.css). */
const COLORS = {
  flowering: '#338ced', leafless: '#e76624', planet: '#00a888',
  neutral: '#efefef', muted: '#7d7d7d', grid: '#2e2e2e',
  surface: '#191919', text: '#efefef', text2: '#9c9c9c',
};

async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)};
  const r = await fetch(path, opt);
  if (r.status === 401) { Shell.showLogin(); throw new Error('signed out'); }
  if (!r.ok) {
    // The API explains errors as {error: "..."}; CloudFront answers a data
    // file it will not serve with XML.
    let why = `${r.status}`;
    try { why = (await r.clone().json()).error || why; } catch (e) { /* not JSON */ }
    const err = new Error(why);
    err.status = r.status;
    throw err;
  }
  return r.json();
}
/* The same, for writes other than POST (the admin console's DELETE). */
async function apiDelete(path) {
  const r = await fetch(path, {method: 'DELETE'});
  if (!r.ok) {
    let why = `${r.status}`;
    try { why = (await r.json()).error || why; } catch (e) { /* not JSON */ }
    throw new Error(why);
  }
  return r.json();
}

const INFO_ICONS = {
  // "i" in a circle; "!" in a triangle.
  info: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8" fill="none" stroke="currentColor" stroke-width="1.6"/><circle cx="10" cy="6.3" r="1.1" fill="currentColor"/><path d="M10 9.2v5.2" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
  warn: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 2.6 18.3 17H1.7Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M10 8v4.3" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="10" cy="14.6" r="1.1" fill="currentColor"/></svg>',
};

const Shell = {
  /* Fill an .info control (shell.css). sections: [{title, rows: [[name,
     value], ...]}]; cautions: sentences. Any caution turns the (i) into an
     amber warning triangle. Values are escaped here. */
  setInfo(id, sections, cautions = []) {
    const el = $(id), btn = el.querySelector('.info-btn'), pop = el.querySelector('.info-pop');
    el.classList.toggle('alert', cautions.length > 0);
    btn.innerHTML = INFO_ICONS[cautions.length ? 'warn' : 'info'];
    btn.setAttribute('aria-label', cautions.length ? 'Image details: needs care' : 'Image details');
    pop.hidden = false;
    pop.innerHTML = sections.map((s) => `<h4>${esc(s.title)}</h4><dl>${
      s.rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>`).join('')
      + cautions.map((c) => `<p class="caution">${esc(c)}</p>`).join('');
    if (!btn.onclick) {
      btn.onclick = (ev) => { ev.stopPropagation(); el.classList.toggle('open'); };
      document.addEventListener('click', (ev) => {
        if (!el.contains(ev.target)) el.classList.remove('open');
      });
    }
  },
  APPS: [
    {id: 'results', href: '/results/', name: 'Review results',
     blurb: 'Compare the drone and Planet classifications of each crown over '
       + 'time, against the labels made by eye, on the drone and Planet images.'},
    {id: 'labeling', href: '/labeling/', name: 'Labeling',
     blurb: 'Label flowering and leaf cover on crowns in the drone images, '
       + 'and correct crown outlines. Queues pick the crowns where a label helps most.'},
    {id: 'admin', href: '/admin/', name: 'Admin',
     blurb: 'Add people by email address and choose which tools each of them can open.'},
  ],
  user: null, role: null, tools: [],
  /* Whether the signed-in user may open a tool ('results', 'labeling', 'admin'). */
  can(tool) { return Shell.tools.includes(tool); },

  /* Build the shell around the page; resolves to the signed-in user, or
   * null after showing the sign-in dialog (the page then stops loading). */
  async init(appId) {
    document.body.insertAdjacentHTML('afterbegin', `
      <div id="login" class="overlay" hidden>
        <form class="dialog" id="login-form">
          <h2>BCI crown portal</h2>
          <div id="login-body"></div>
        </form>
      </div>
      <div id="dialog" class="overlay" hidden>
        <div class="dialog wide">
          <button class="close" id="dialog-close" aria-label="Close">×</button>
          <div id="dialog-body"></div>
        </div>
      </div>`);
    const top = document.querySelector('header');
    top.insertAdjacentHTML('afterbegin', '<a class="brand" href="/">BCI crowns</a><nav id="apps"></nav>');
    top.insertAdjacentHTML('beforeend', '<button id="user-btn" title="Sign out" hidden></button>');
    $('dialog-close').onclick = Shell.closeDialog;
    $('dialog').onclick = (e) => { if (e.target === $('dialog')) Shell.closeDialog(); };
    const me = await (await fetch('/api/me')).json();
    Shell.signin = me.signin;
    if (!me.user) { Shell.showLogin(); return null; }
    Shell.user = me.user; Shell.role = me.role; Shell.tools = me.tools;
    // Only the tools this person has been given are offered.
    $('apps').innerHTML = Shell.APPS.filter((a) => Shell.can(a.id)).map((a) =>
      `<a href="${a.href}"${a.id === appId ? ' class="on"' : ''}>${a.name}</a>`).join('');
    $('user-btn').hidden = false;
    $('user-btn').textContent = me.user;
    $('user-btn').onclick = async () => {
      if (!confirm(`Sign out ${me.user}?`)) return;
      const r = await api('/api/logout', {});
      location.href = r.next || '/';
    };
    if (appId && !Shell.can(appId)) {
      const app = Shell.APPS.find((a) => a.id === appId);
      for (const el of top.querySelectorAll(':scope > :not(.brand):not(#apps):not(#user-btn):not(.spacer)')) el.hidden = true;
      (document.querySelector('main') || document.body).innerHTML = `
        <div class="notice"><h2>No access to ${esc(app.name)}</h2>
          <p class="muted">You are signed in as ${esc(me.user)}, and this tool has not been
            turned on for you. An admin can turn it on.</p>
          <p><a href="/">Back to the start page</a></p></div>`;
      return null;
    }
    return me;
  },
  /* Make the edge between the map and the bottom pane draggable. The height
     is kept per app in this browser; a double click restores the default.
     onResize runs as the pane changes so charts and the map can refit. */
  splitter(appId, onResize) {
    const main = document.querySelector('main'), root = document.documentElement;
    const key = `portal.bottomH.${appId}`, MIN = 48, MAP_MIN = 120;
    const bar = document.createElement('div');
    bar.id = 'split'; bar.tabIndex = 0;
    bar.setAttribute('role', 'separator');
    bar.setAttribute('aria-orientation', 'horizontal');
    bar.title = 'Drag to resize (double-click to reset)';
    main.appendChild(bar);
    let frame = 0;
    const refit = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(onResize); };
    const set = (h, save = true) => {
      const px = Math.round(Math.max(MIN, Math.min(main.clientHeight - MAP_MIN, h)));
      root.style.setProperty('--bottom-h', `${px}px`);
      if (save) localStorage.setItem(key, px);
      refit();
    };
    const saved = +localStorage.getItem(key);
    if (saved) set(saved, false);
    bar.onpointerdown = (ev) => {
      ev.preventDefault();
      try { bar.setPointerCapture(ev.pointerId); } catch (e) { /* a synthetic event has no pointer to capture */ }
      bar.classList.add('dragging'); document.body.classList.add('splitting');
      const bottom = () => main.getBoundingClientRect().bottom;
      bar.onpointermove = (e) => set(bottom() - e.clientY);
      bar.onpointerup = bar.onpointercancel = () => {
        bar.onpointermove = null;
        bar.classList.remove('dragging'); document.body.classList.remove('splitting');
      };
    };
    bar.ondblclick = () => {
      root.style.removeProperty('--bottom-h'); localStorage.removeItem(key); refit();
    };
    bar.onkeydown = (ev) => {
      const d = {ArrowUp: 24, ArrowDown: -24}[ev.key];
      if (!d) return;
      ev.preventDefault(); ev.stopPropagation();
      set($('bottom').getBoundingClientRect().height + d);
    };
    // A smaller window must not leave the pane taller than the page allows.
    window.addEventListener('resize', () => {
      if (root.style.getPropertyValue('--bottom-h')) set(parseFloat(root.style.getPropertyValue('--bottom-h')), false);
    });
  },
  /* Ask the visitor to sign in. Hosted, that is a link to the sign-in page
     (which comes back here); locally, a box for the email address. */
  showLogin() {
    if (!$('login').hidden) return;
    const here = location.pathname + location.search;
    if (Shell.signin === 'local') {
      $('login-body').innerHTML = `
        <p class="muted">Local development build: enter your email address. The first
          person to sign in becomes the admin.</p>
        <input id="login-email" type="email" placeholder="you@example.org" autocomplete="email" required>
        <p id="login-msg" class="warn" hidden></p>
        <button class="primary" type="submit">Sign in</button>`;
      $('login-form').onsubmit = async (e) => {
        e.preventDefault();
        try {
          await api('/api/login', {email: $('login-email').value});
          location.reload();
        } catch (err) {
          $('login-msg').textContent = err.message; $('login-msg').hidden = false;
        }
      };
    } else {
      $('login-body').innerHTML = `
        <p class="muted">Sign in to continue. Access is by invitation: an admin adds your
          email address and you receive a temporary password by email.</p>
        <a class="button primary" href="${esc(Shell.signin || '/auth/login')}?next=${encodeURIComponent(here)}">Sign in</a>`;
      $('login-form').onsubmit = (e) => e.preventDefault();
    }
    $('login').hidden = false;
    const box = $('login-email');
    if (box) box.focus();
  },
  dialog(html) { $('dialog-body').innerHTML = html; $('dialog').hidden = false; },
  closeDialog() { $('dialog').hidden = true; },
  /* True while a dialog has the keyboard; Escape closes the plain dialog. */
  modalKey(ev) {
    if ($('dialog').hidden && $('login').hidden) return false;
    if (ev.key === 'Escape') Shell.closeDialog();
    return true;
  },
};
