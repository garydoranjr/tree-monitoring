/* Shared page shell for the BCI crown portal: sign-in, the header's app
 * links and user menu (language, sign out), the dialog, and the JSON helper.
 * Every page loads it after ../shared/i18n.js and calls Shell.init('<app id>').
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

// A person, for the user menu's button (the address is in the menu).
const USER_ICON = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="6.6" r="3.4" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3.4 17.2c.9-3.3 3.6-5.2 6.6-5.2s5.7 1.9 6.6 5.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';

const Shell = {
  /* Fill an .info control (shell.css). sections: [{title, rows: [[name,
     value], ...]}]; cautions: sentences. Any caution turns the (i) into an
     amber warning triangle. Values are escaped here. */
  setInfo(id, sections, cautions = []) {
    const el = $(id), btn = el.querySelector('.info-btn'), pop = el.querySelector('.info-pop');
    el.classList.toggle('alert', cautions.length > 0);
    btn.innerHTML = INFO_ICONS[cautions.length ? 'warn' : 'info'];
    btn.setAttribute('aria-label', t(cautions.length ? 'shell.imageDetailsCare' : 'shell.imageDetails'));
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
  /* The tools; name and blurb are read in the current language. */
  APPS: ['results', 'labeling', 'admin'].map((id) => ({
    id, href: `/${id}/`,
    get name() { return t(`app.${id}.name`); },
    get blurb() { return t(`app.${id}.blurb`); },
  })),
  user: null, role: null, tools: [],
  /* Whether the signed-in user may open a tool ('results', 'labeling', 'admin'). */
  can(tool) { return Shell.tools.includes(tool); },

  /* Build the shell around the page; resolves to the signed-in user, or
   * null after showing the sign-in dialog (the page then stops loading). */
  async init(appId) {
    document.body.insertAdjacentHTML('afterbegin', `
      <div id="login" class="overlay" hidden>
        <form class="dialog" id="login-form">
          <div class="lang-switch" role="group" aria-label="Language / Idioma">${
            I18n.LANGS.map((l) => `<button type="button" data-lang="${l}"${
              l === I18n.lang ? ' class="on"' : ''}>${I18n.NAMES[l]}</button>`).join('')}</div>
          <h2 data-i18n="shell.portalName">${t('shell.portalName')}</h2>
          <div id="login-body"></div>
        </form>
      </div>
      <div id="dialog" class="overlay" hidden>
        <div class="dialog wide">
          <button class="close" id="dialog-close" data-i18n-aria-label="shell.close" aria-label="${t('shell.close')}">×</button>
          <div id="dialog-body"></div>
        </div>
      </div>`);
    const top = document.querySelector('header');
    top.insertAdjacentHTML('afterbegin',
      `<a class="brand" href="/" data-i18n="shell.brand">${t('shell.brand')}</a><nav id="apps"></nav>`);
    top.insertAdjacentHTML('beforeend', '<div id="user-menu" hidden></div>');
    $('dialog-close').onclick = Shell.closeDialog;
    $('dialog').onclick = (e) => { if (e.target === $('dialog')) Shell.closeDialog(); };
    // Before sign-in the language is chosen on the sign-in box, for this browser.
    for (const b of $('login').querySelectorAll('[data-lang]')) {
      b.onclick = () => { I18n.use(b.dataset.lang); location.reload(); };
    }
    const me = await (await fetch('/api/me')).json();
    Shell.signin = me.signin;
    if (!me.user) { Shell.showLogin(); return null; }
    Shell.user = me.user; Shell.role = me.role; Shell.tools = me.tools;
    // A language saved on the account wins over this browser's; a choice made
    // here before the account had one is saved to it.
    if (me.lang && me.lang !== I18n.pref) {
      I18n.use(me.lang);
      I18n.apply();
    } else if (!me.lang && I18n.pref !== 'auto') {
      api('/api/prefs', {lang: I18n.pref}).catch(() => { /* kept in this browser anyway */ });
    }
    // Only the tools this person has been given are offered.
    $('apps').innerHTML = Shell.APPS.filter((a) => Shell.can(a.id)).map((a) =>
      `<a href="${a.href}"${a.id === appId ? ' class="on"' : ''}>${a.name}</a>`).join('');
    Shell.userMenu();
    if (appId && !Shell.can(appId)) {
      const app = Shell.APPS.find((a) => a.id === appId);
      for (const el of top.querySelectorAll(':scope > :not(.brand):not(#apps):not(#user-menu):not(.spacer)')) el.hidden = true;
      (document.querySelector('main') || document.body).innerHTML = `
        <div class="notice"><h2>${esc(t('shell.noAccessTitle', {app: app.name}))}</h2>
          <p class="muted">${esc(t('shell.noAccessText', {user: me.user}))}</p>
          <p><a href="/">${esc(t('shell.backToStart'))}</a></p></div>`;
      return null;
    }
    return me;
  },
  /* The menu at the top right: who is signed in, the language, sign out. */
  userMenu() {
    const box = $('user-menu');
    const choices = ['auto', ...I18n.LANGS].map((l) => `
      <button role="menuitemradio" data-lang="${l}" aria-checked="${l === I18n.pref}">${
        l === 'auto' ? esc(t('shell.langAuto')) : I18n.NAMES[l]}</button>`).join('');
    box.innerHTML = `
      <button id="user-btn" aria-haspopup="menu" aria-expanded="false" title="${esc(Shell.user)}"
        aria-label="${esc(t('shell.userMenu', {user: Shell.user}))}">${USER_ICON}</button>
      <div class="menu" role="menu" hidden>
        <div class="menu-label">${esc(t('shell.signedInAs'))}<br><b>${esc(Shell.user)}</b></div>
        <div class="menu-label" id="lang-label">${esc(t('shell.language'))}</div>
        <div role="group" aria-labelledby="lang-label">${choices}</div>
        <hr>
        <button role="menuitem" id="sign-out">${esc(t('shell.signOut'))}</button>
      </div>`;
    box.hidden = false;
    const btn = $('user-btn'), menu = box.querySelector('.menu');
    const items = () => [...menu.querySelectorAll('button')];
    const open = (on) => {
      menu.hidden = !on;
      btn.setAttribute('aria-expanded', String(on));
      if (on) (menu.querySelector('[aria-checked="true"]') || items()[0]).focus();
    };
    btn.onclick = (ev) => { ev.stopPropagation(); open(menu.hidden); };
    document.addEventListener('click', (ev) => { if (!box.contains(ev.target)) open(false); });
    menu.addEventListener('keydown', (ev) => {
      // The menu keeps its keys to itself (the pages have single-key shortcuts).
      ev.stopPropagation();
      const all = items(), i = all.indexOf(document.activeElement);
      if (ev.key === 'Escape') { open(false); btn.focus(); } else if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
        ev.preventDefault();
        all[(i + (ev.key === 'ArrowDown' ? 1 : all.length - 1)) % all.length].focus();
      }
    });
    for (const b of menu.querySelectorAll('[data-lang]')) {
      b.onclick = async () => {
        if (b.dataset.lang === I18n.pref) { open(false); return; }
        I18n.use(b.dataset.lang);
        try { await api('/api/prefs', {lang: I18n.pref}); } catch (e) { /* kept in this browser */ }
        location.reload();
      };
    }
    $('sign-out').onclick = async () => {
      open(false);
      if (!confirm(t('shell.signOutConfirm', {user: Shell.user}))) return;
      const r = await api('/api/logout', {});
      location.href = r.next || '/';
    };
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
    bar.title = t('shell.splitter');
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
        <p class="muted">${esc(t('login.local'))}</p>
        <input id="login-email" type="email" placeholder="${esc(t('login.placeholder'))}" autocomplete="email" required>
        <p id="login-msg" class="warn" hidden></p>
        <button class="primary" type="submit">${esc(t('login.signIn'))}</button>`;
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
      // Cognito's own sign-in page is only in English; the note says so.
      const note = t('login.pageInEnglish');
      $('login-body').innerHTML = `
        <p class="muted">${esc(t('login.hosted'))}</p>
        ${note ? `<p class="muted">${esc(note)}</p>` : ''}
        <a class="button primary" href="${esc(Shell.signin || '/auth/login')}?next=${encodeURIComponent(here)}">${esc(t('login.signIn'))}</a>`;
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
