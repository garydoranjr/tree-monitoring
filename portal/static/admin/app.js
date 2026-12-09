/* Admin console: who may sign in, and which tools each person may open. */
'use strict';

const TOOL_NAMES = {results: 'Review results', labeling: 'Labeling', admin: 'Admin'};
const TOOL_NOTES = {
  results: 'See the per-crown comparison of the drone and Planet classifications, with the drone and Planet images.',
  labeling: 'Label crowns and correct outlines; their work is saved under their email address.',
  admin: 'Open this page: add and remove people and change anyone\'s tools.',
};
const STATUS_NOTES = {
  invited: 'Invitation sent; has not signed in yet',
  active: 'Has signed in',
  added: 'Has not signed in yet',
  disabled: 'Sign-in turned off',
};
let state = {users: [], tools: [], defaultTools: [], me: null};

function say(id, text, good) {
  const el = $(id);
  el.textContent = text || '';
  el.hidden = !text;
  el.className = `msg ${good ? 'good' : 'bad'}`;
}
function when(iso) {
  if (!iso) return '–';
  return new Date(iso).toLocaleDateString(undefined, {year: 'numeric', month: 'short', day: 'numeric'});
}

function render() {
  const {users, tools, me} = state;
  $('people-title').textContent = `People (${users.length})`;
  $('people').querySelector('thead').innerHTML = `<tr><th>Email</th><th>Status</th>${
    tools.map((t) => `<th class="tool">${TOOL_NAMES[t]}</th>`).join('')
  }<th>Labels</th><th>Last sign-in</th><th></th></tr>`;
  const rows = [...users].sort((a, b) => a.email.localeCompare(b.email));
  $('people').querySelector('tbody').innerHTML = rows.map((u) => {
    const self = u.email === me;
    return `<tr data-email="${esc(u.email)}">
      <td>${esc(u.email)}${self ? ' <span class="you">(you)</span>' : ''}</td>
      <td><span class="status ${esc(u.status)}" title="${esc(STATUS_NOTES[u.status] || u.status)}">${esc(u.status)}</span></td>
      ${tools.map((t) => `<td class="tool"><input type="checkbox" data-tool="${t}"
          aria-label="${TOOL_NAMES[t]} for ${esc(u.email)}"${u.tools.includes(t) ? ' checked' : ''}${
          self && t === 'admin' ? ' disabled title="You cannot remove your own admin access"' : ''}></td>`).join('')}
      <td class="num">${u.labels}</td>
      <td>${when(u.last_login)}</td>
      <td class="row-actions">${u.status === 'invited' ? '<button data-act="resend" title="Email a new temporary password">Resend invitation</button>' : ''}${
        self ? '' : '<button data-act="remove" class="danger">Remove</button>'}</td>
    </tr>`;
  }).join('');
}

async function load() {
  state = await api('/api/admin/users');
  render();
}

function wire() {
  $('add-tools').innerHTML = state.tools.map((t) => `<label><input type="checkbox" value="${t}"${
    state.defaultTools.includes(t) ? ' checked' : ''}> ${TOOL_NAMES[t]}</label>`).join('');
  $('tool-notes').innerHTML = `<dl>${state.tools.map((t) =>
    `<dt>${TOOL_NAMES[t]}</dt><dd>${TOOL_NOTES[t]}</dd>`).join('')}</dl>`;

  $('add-form').onsubmit = async (ev) => {
    ev.preventDefault();
    const email = $('add-email').value.trim();
    const tools = [...$('add-tools').querySelectorAll('input:checked')].map((b) => b.value);
    $('add-btn').disabled = true;
    try {
      await api('/api/admin/users', {email, tools});
      $('add-email').value = '';
      await load();
      say('add-msg', `Added ${email.toLowerCase()}.`, true);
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
        say('people-msg', `A new invitation was sent to ${email}.`, true);
        btn.disabled = false;
      } else if (confirm(`Remove ${email}? They will no longer be able to sign in. `
          + 'Labels they made are kept.')) {
        await apiDelete(`/api/admin/users/${encodeURIComponent(email)}`);
        await load();
        say('people-msg', `Removed ${email}.`, true);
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
