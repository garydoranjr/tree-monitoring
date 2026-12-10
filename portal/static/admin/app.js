/* Admin console: who may sign in, and which tools each person may open. */
'use strict';

// Names and notes in the current language (../shared/strings.*.js).
const toolName = (tool) => t(`app.${tool}.name`);
const toolNote = (tool) => t(`admin.note.${tool}`);
const statusName = (s) => t(`admin.status.${s}`);
const statusNote = (s) => t(`admin.statusNote.${s}`);
let state = {users: [], tools: [], defaultTools: [], me: null};

function say(id, text, good) {
  const el = $(id);
  el.textContent = text || '';
  el.hidden = !text;
  el.className = `msg ${good ? 'good' : 'bad'}`;
}
function when(iso) {
  if (!iso) return '–';
  return new Date(iso).toLocaleDateString(I18n.locale, {year: 'numeric', month: 'short', day: 'numeric'});
}

function render() {
  const {users, tools, me} = state;
  $('people-title').textContent = t('admin.peopleN', {n: users.length});
  $('people').querySelector('thead').innerHTML = `<tr><th>${esc(t('admin.col.email'))}</th><th>${
    esc(t('admin.col.status'))}</th>${
    tools.map((tool) => `<th class="tool">${esc(toolName(tool))}</th>`).join('')
  }<th>${esc(t('admin.col.labels'))}</th><th>${esc(t('admin.col.lastLogin'))}</th><th></th></tr>`;
  const rows = [...users].sort((a, b) => a.email.localeCompare(b.email));
  $('people').querySelector('tbody').innerHTML = rows.map((u) => {
    const self = u.email === me;
    return `<tr data-email="${esc(u.email)}">
      <td>${esc(u.email)}${self ? ` <span class="you">${esc(t('admin.you'))}</span>` : ''}</td>
      <td><span class="status ${esc(u.status)}" title="${esc(statusNote(u.status))}">${esc(statusName(u.status))}</span></td>
      ${tools.map((tool) => `<td class="tool"><input type="checkbox" data-tool="${tool}"
          aria-label="${esc(t('admin.toolFor', {tool: toolName(tool), email: u.email}))}"${u.tools.includes(tool) ? ' checked' : ''}${
          self && tool === 'admin' ? ` disabled title="${esc(t('admin.ownAdmin'))}"` : ''}></td>`).join('')}
      <td class="num">${I18n.num(u.labels)}</td>
      <td>${when(u.last_login)}</td>
      <td class="row-actions">${u.status === 'invited' ? `<button data-act="resend" title="${
        esc(t('admin.resendTitle'))}">${esc(t('admin.resend'))}</button>` : ''}${
        self ? '' : `<button data-act="remove" class="danger">${esc(t('admin.remove'))}</button>`}</td>
    </tr>`;
  }).join('');
}

async function load() {
  state = await api('/api/admin/users');
  render();
}

function wire() {
  $('add-tools').innerHTML = state.tools.map((tool) => `<label><input type="checkbox" value="${tool}"${
    state.defaultTools.includes(tool) ? ' checked' : ''}> ${esc(toolName(tool))}</label>`).join('');
  $('tool-notes').innerHTML = `<dl>${state.tools.map((tool) =>
    `<dt>${esc(toolName(tool))}</dt><dd>${esc(toolNote(tool))}</dd>`).join('')}</dl>`;

  $('add-form').onsubmit = async (ev) => {
    ev.preventDefault();
    const email = $('add-email').value.trim();
    const tools = [...$('add-tools').querySelectorAll('input:checked')].map((b) => b.value);
    $('add-btn').disabled = true;
    try {
      await api('/api/admin/users', {email, tools});
      $('add-email').value = '';
      await load();
      say('add-msg', t('admin.added', {email: email.toLowerCase()}), true);
    } catch (e) {
      say('add-msg', e.message);
    }
    $('add-btn').disabled = false;
  };

  $('people').onchange = async (ev) => {
    const box = ev.target.closest('input[data-tool]');
    if (!box) return;
    const row = box.closest('tr'), email = row.dataset.email;
    const tools = [...row.querySelectorAll('input[data-tool]:checked')].map((b) => b.dataset.tool);
    box.disabled = true;
    try {
      const r = await api(`/api/admin/users/${encodeURIComponent(email)}/tools`, {tools});
      state.users.find((u) => u.email === email).tools = r.tools;
      say('people-msg', '');
    } catch (e) {
      box.checked = !box.checked;          // the change did not happen
      say('people-msg', `${email}: ${e.message}`);
    }
    box.disabled = false;
  };

  $('people').onclick = async (ev) => {
    const btn = ev.target.closest('button[data-act]');
    if (!btn) return;
    const email = btn.closest('tr').dataset.email;
    try {
      if (btn.dataset.act === 'resend') {
        btn.disabled = true;
        await api(`/api/admin/users/${encodeURIComponent(email)}/resend`, {});
        say('people-msg', t('admin.resent', {email}), true);
        btn.disabled = false;
      } else if (confirm(t('admin.removeConfirm', {email}))) {
        await apiDelete(`/api/admin/users/${encodeURIComponent(email)}`);
        await load();
        say('people-msg', t('admin.removed', {email}), true);
      }
    } catch (e) {
      say('people-msg', `${email}: ${e.message}`);
      btn.disabled = false;
    }
  };
}

(async () => {
  if (!await Shell.init('admin')) return;
  await load();
  wire();
})().catch((e) => { console.error(e); });
