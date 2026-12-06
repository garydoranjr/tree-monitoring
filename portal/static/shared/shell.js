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
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
  return r.json();
}

const Shell = {
  APPS: [
    {id: 'labeling', href: '/labeling/', name: 'Labeling',
     blurb: 'Label flowering and leaf cover on crowns in the drone images, '
       + 'and correct crown outlines. Queues pick the crowns where a label helps most.'},
    {id: 'results', href: '/results/', name: 'Review results',
     blurb: 'Compare the drone and Planet classifications of each crown over '
       + 'time, against the labels made by eye, on the drone and Planet images.'},
  ],
  user: null, role: null,

  /* Build the shell around the page; resolves to the signed-in user, or
   * null after showing the sign-in dialog (the page then stops loading). */
  async init(appId) {
    document.body.insertAdjacentHTML('afterbegin', `
      <div id="login" class="overlay" hidden>
        <form class="dialog" id="login-form">
          <h2>BCI crown portal</h2>
          <p class="muted">Local development build. Enter the name your work
            is saved under; the hosted version will use Google sign-in instead.</p>
          <input id="login-name" placeholder="Your name" autocomplete="off" required>
          <button class="primary" type="submit">Start</button>
        </form>
      </div>
      <div id="dialog" class="overlay" hidden>
        <div class="dialog wide">
          <button class="close" id="dialog-close" aria-label="Close">×</button>
          <div id="dialog-body"></div>
        </div>
      </div>`);
    const top = document.querySelector('header');
    top.insertAdjacentHTML('afterbegin', `
      <a class="brand" href="/">BCI crowns</a>
      <nav id="apps">${Shell.APPS.map((a) =>
        `<a href="${a.href}"${a.id === appId ? ' class="on"' : ''}>${a.name}</a>`).join('')}</nav>`);
    top.insertAdjacentHTML('beforeend', '<button id="user-btn" title="Sign out"></button>');
    $('dialog-close').onclick = Shell.closeDialog;
    $('dialog').onclick = (e) => { if (e.target === $('dialog')) Shell.closeDialog(); };
    $('login-form').onsubmit = async (e) => {
      e.preventDefault();
      await api('/api/login', {name: $('login-name').value});
      location.reload();
    };
    $('user-btn').onclick = async () => {
      if (confirm('Sign out?')) { await api('/api/logout', {}); location.reload(); }
    };
    const me = await (await fetch('/api/me')).json();
    if (!me.user) { $('user-btn').hidden = true; Shell.showLogin(); return null; }
    Shell.user = me.user; Shell.role = me.role;
    $('user-btn').textContent = `${me.user}${me.role === 'admin' ? ' (admin)' : ''}`;
    return me;
  },
  showLogin() { $('login').hidden = false; $('login-name').focus(); },
  dialog(html) { $('dialog-body').innerHTML = html; $('dialog').hidden = false; },
  closeDialog() { $('dialog').hidden = true; },
  /* True while a dialog has the keyboard; Escape closes the plain dialog. */
  modalKey(ev) {
    if ($('dialog').hidden && $('login').hidden) return false;
    if (ev.key === 'Escape') Shell.closeDialog();
    return true;
  },
};
