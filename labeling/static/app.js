/* Crown labeling tool: browser side.
 *
 * The map and the crown thumbnails read the mosaics directly from
 * cloud-optimized GeoTIFFs (/cogs/<date>.tif) with HTTP range requests:
 * OpenLayers for the map, geotiff.js for the thumbnails. Everything else
 * goes through the small JSON API in server.py.
 */
'use strict';

const $ = (id) => document.getElementById(id);
const C1 = '#338ced', C2 = '#e76624';        // flowering, leafless
const CHIP_PX = 104, CHIPS_EACH_SIDE = 4;

const S = {
  cfg: null, dates: [], dateIdx: -1, date: null,
  mode: 'browse', task: null,
  crownId: null, crown: null, feats: new Map(),
  form: null, t0: 0, colorBy: 'plain',
  edit: null,            // {tool, original, dirty}
  nativeRes: null, token: 0,
};

async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)};
  const r = await fetch(path, opt);
  if (r.status === 401) { showLogin(); throw new Error('signed out'); }
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
  return r.json();
}

/* ---------------------------------------------------------------- map */

const proj = new ol.proj.Projection({code: 'EPSG:32617', units: 'm'});
ol.proj.addProjection(proj);
const imgLayer = new ol.layer.WebGLTile({});
const vecSource = new ol.source.Vector();
const styleCache = new Map();

function cachedStyle(color, width) {
  const key = color + width;
  if (!styleCache.has(key)) {
    styleCache.set(key, new ol.style.Style({
      stroke: new ol.style.Stroke({color, width}),
      fill: new ol.style.Fill({color: 'rgba(0,0,0,0)'})}));
  }
  return styleCache.get(key);
}
const selectedStyle = [
  new ol.style.Style({stroke: new ol.style.Stroke({color: 'rgba(0,0,0,.75)', width: 5})}),
  new ol.style.Style({stroke: new ol.style.Stroke({color: '#ffffff', width: 2.5}),
                      fill: new ol.style.Fill({color: 'rgba(0,0,0,0)'})}),
];

function probStyle(p, rgb) {
  if (p == null) return cachedStyle('rgba(255,255,255,.25)', 1);
  if (p < 0.1) return cachedStyle('rgba(255,255,255,.35)', 1);
  const a = (0.45 + 0.55 * p).toFixed(2);
  return cachedStyle(`rgba(${rgb},${a})`, 1 + Math.round(p * 6) / 2);
}

function crownStyle(f) {
  if (f.getId() === S.crownId) return selectedStyle;
  switch (S.colorBy) {
    case 'off': return null;
    case 'status':
      if (f.get('nt')) return cachedStyle('#338ced', 2);
      if (f.get('nl')) return cachedStyle('#00a888', 1.5);
      return cachedStyle('rgba(255,255,255,.8)', 1);
    case 'pf': return probStyle(f.get('pf'), '51,140,237');
    case 'pd': return probStyle(f.get('pd'), '231,102,36');
    default: return cachedStyle('rgba(255,255,255,.7)', 1);
  }
}
const vecLayer = new ol.layer.Vector({source: vecSource, style: crownStyle});

const view = new ol.View({
  projection: proj, center: [626000, 1012000], resolution: 0.6,
  minResolution: 0.004, maxResolution: 3, constrainResolution: false,
});
const map = new ol.Map({target: 'map', layers: [imgLayer, vecLayer], view});

function updateLegend() {
  const items = {
    status: [['#338ced', 'labeled in this tool'], ['#00a888', 'imported label'],
             ['rgba(255,255,255,.8)', 'unlabeled']],
    pf: [[C1, 'flowering probability: heavier line = higher']],
    pd: [[C2, 'leafless probability: heavier line = higher']],
  }[S.colorBy] || [];
  $('map-legend').innerHTML = items.map(
    ([c, t]) => `<span><i style="border-color:${c}"></i>${t}</span>`).join('');
}

function updateScale() {
  const res = view.getResolution();
  if (!res) return;
  const cm = res * 100;
  let text = `${cm < 10 ? cm.toFixed(1) : cm.toFixed(0)} cm per screen pixel`;
  if (S.nativeRes) {
    const k = S.nativeRes / (res * (window.devicePixelRatio || 1));
    text += k >= 0.995 ? ` · full resolution${k > 1.05 ? ` ×${k.toFixed(1)}` : ''}`
                       : ` · ${(k * 100).toFixed(0)}% of full resolution`;
  }
  $('scale').textContent = text;
}
view.on('change:resolution', updateScale);

// Image sources of the last few flights are kept, so stepping back and forth
// between neighboring flights does not reload tiles. Evicted sources are left
// to the garbage collector: disposing a source the layer has just released
// left the map black.
const sources = new Map();
const MAX_SOURCES = 5;

function imageSource(date) {
  let src = sources.get(date);
  sources.delete(date);
  if (!src) {
    src = new ol.source.GeoTIFF({
      sources: [{url: `/cogs/${date}.tif`}], convertToRGB: true,
      projection: proj, interpolate: false});
  }
  sources.set(date, src);
  while (sources.size > MAX_SOURCES) sources.delete(sources.keys().next().value);
  return src;
}

function setImagery(date) {
  const info = S.dates[S.dateIdx];
  S.nativeRes = null;
  if (!info.cog) {
    imgLayer.setSource(null);
    $('map-msg').textContent = `The browser copy of the ${date} mosaic has not `
      + 'been made yet (labeling/make_cogs.py). Outlines are still shown.';
    $('map-msg').hidden = false;
  } else {
    $('map-msg').hidden = true;
    const src = imageSource(date);
    imgLayer.setSource(src);
    src.getView().then((v) => {
      if (imgLayer.getSource() !== src) return;
      S.nativeRes = Math.min(...v.resolutions);
      updateScale();
    });
  }
}

let dateLoad = Promise.resolve();

function setDate(date) {
  // A second request for the flight already being loaded waits for that
  // load instead of returning before its outlines are on the map.
  const idx = S.dates.findIndex((d) => d.date === date);
  if (idx < 0 || date === S.date) return dateLoad;
  dateLoad = loadDate(date, idx);
  return dateLoad;
}

async function loadDate(date, idx) {
  cancelEdit();
  S.dateIdx = idx; S.date = date;
  $('date-select').value = date;
  $('sensor').textContent = S.dates[idx].sensor;
  $('label-date').textContent = date;
  setImagery(date);
  const rows = await api(`/api/outlines/${date}`);
  if (S.date !== date) return;
  vecSource.clear();
  S.feats.clear();
  const feats = rows.map((r) => {
    const f = new ol.Feature({geometry: new ol.geom.Polygon([r.c])});
    f.setId(r.id);
    f.setProperties({tag: r.tag, latin: r.latin, od: r.od, v: r.v,
                     pf: r.pf, pd: r.pd, nl: r.nl, nt: r.nt});
    S.feats.set(r.id, f);
    return f;
  });
  vecSource.addFeatures(feats);
}

function stepDate(dir) {
  // Step to the neighboring flight that has imagery.
  let i = S.dateIdx + dir;
  while (i >= 0 && i < S.dates.length && !S.dates[i].cog) i += dir;
  if (i >= 0 && i < S.dates.length) goTo(S.crownId, S.dates[i].date, {keepView: true});
}

function fitCrown() {
  const f = S.feats.get(S.crownId);
  if (!f) return;
  const size = map.getSize();
  view.fit(f.getGeometry(), {padding: [70, 70, 70, 70], duration: 150,
                             maxZoom: 30, size});
}
function fitNative() {
  if (!S.nativeRes) return;
  const f = S.feats.get(S.crownId);
  view.animate({resolution: S.nativeRes / (window.devicePixelRatio || 1),
                center: f ? ol.extent.getCenter(f.getGeometry().getExtent())
                          : view.getCenter(), duration: 150});
}
function fitPlot() {
  const e = S.cfg.extent;
  view.fit([e[0] - 30, e[1] - 30, e[2] + 30, e[3] + 30], {duration: 150});
}

map.on('singleclick', (ev) => {
  if (S.edit) return;
  let best = null, bestArea = Infinity;
  map.forEachFeatureAtPixel(ev.pixel, (f) => {
    const a = f.getGeometry().getArea();
    if (a < bestArea) { best = f; bestArea = a; }
  }, {layerFilter: (l) => l === vecLayer});
  if (best) goTo(best.getId(), S.date, {keepView: true});
});

/* ------------------------------------------------- selection and tasks */

async function goTo(crownId, date, opts = {}) {
  if (S.edit && S.edit.dirty && !confirm('Discard the unsaved outline edit?')) return;
  const token = ++S.token;
  await setDate(date);
  if (token !== S.token) return;
  if (crownId && crownId !== S.crownId) {
    S.crownId = crownId;
    S.crown = null;
    S.crown = await api(`/api/crown/${crownId}`);
    if (token !== S.token) return;
  }
  vecLayer.changed();
  if (!opts.keepView) fitCrown();
  S.t0 = performance.now();
  renderSide();
  drawChart();
  renderChips();
}

async function refreshCrown() {
  S.crown = await api(`/api/crown/${S.crownId}`);
  renderSide(); drawChart(); renderChips();
}

async function nextTask() {
  const {task} = await api(`/api/task/next?queue=${S.mode}`);
  S.task = task;
  if (!task) {
    $('task-info').textContent = 'This queue is empty.';
    return;
  }
  $('task-info').textContent = `chosen because: ${REASONS[task.reason] || task.reason}`;
  await goTo(task.crown_id, task.date);
  refreshProgress();
}

const REASONS = {
  uncertain_flowering: 'flowering probability near 50%',
  uncertain_leafing: 'leafless probability near 50%',
  likely_flowering: 'model thinks it is flowering',
  temporal_outlier: 'prediction unlike the flights before and after',
  under_labeled: 'species or camera with few labels',
  random: 'random sample',
  low_stri_score: 'outline has a low quality score',
  marked_bad: 'outline was marked bad or okay',
  disagree_missed_flowering: 'labeled flowering, but the model gives a low probability',
  disagree_extra_flowering: 'labeled not flowering, but the model gives a high probability',
  disagree_leafing: 'labeled leaf cover does not match the model\'s leafless probability',
  inherited_outline: 'outline copied from an earlier flight, never checked',
};

const EVENT_MODES = new Set(['events', 'review']);   // queues finished by saving a label

function taskMatches() {
  return S.task && S.task.crown_id === S.crownId && S.task.date === S.date;
}

async function setMode(mode) {
  S.mode = mode;
  for (const b of $('mode').children) b.classList.toggle('on', b.dataset.mode === mode);
  S.task = null;
  $('task-info').textContent = '';
  $('side').classList.toggle('review', mode === 'review');
  if (mode === 'browse') {
    if (S.crownId) renderSide();
  } else {
    await nextTask();
  }
}

async function refreshProgress() {
  const s = await api('/api/stats');
  const q = s.queues[S.mode === 'browse' ? 'events' : S.mode] || {};
  $('progress').textContent =
    `${s.today} labeled today · ${q.open || 0} left in ${{outlines: 'outline', review: 'disagreement'}[S.mode] || 'event'} queue`;
}

/* ------------------------------------------------------------- side */

function pct(p) { return p == null ? '–' : `${Math.round(p * 100)}%`; }
function esc(s) { return String(s ?? '').replace(/[&<>"]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c])); }

function setSeg(id, value) {
  for (const b of $(id).children) b.classList.toggle('on', b.dataset.v === String(value));
}

function loadForm() {
  const mine = S.crown.labels.find(
    (l) => l.date === S.date && l.source === 'tool' && l.user === S.cfg.user);
  S.form = mine ? {
    is_flowering: mine.is_flowering, flowering_intensity: mine.flowering_intensity,
    leafing: mine.leafing, segmentation: mine.segmentation,
    not_visible: !!mine.not_visible, dead: !!mine.dead, notes: mine.notes || '',
  } : {is_flowering: null, flowering_intensity: null, leafing: null,
       segmentation: null, not_visible: false, dead: false, notes: ''};
  $('save-msg').textContent = mine ? 'You already labeled this; saving replaces it.' : '';
  syncForm();
}

function syncForm() {
  const f = S.form;
  setSeg('f-flowering', f.is_flowering);
  setSeg('f-leafing', f.leafing);
  setSeg('f-seg', f.segmentation);
  $('intensity-field').hidden = !(f.is_flowering === 'yes' || f.is_flowering === 'maybe');
  $('f-intensity').value = f.flowering_intensity ?? 50;
  $('f-intensity-out').textContent = f.flowering_intensity == null ? 'not set' : `${f.flowering_intensity}%`;
  $('f-notvisible').checked = f.not_visible;
  $('f-dead').checked = f.dead;
  $('f-notes').value = f.notes;
}

function renderSide() {
  if (!S.crown) return;
  const c = S.crown.crown;
  const pred = S.crown.series.find((r) => r.date === S.date) || {};
  const f = S.feats.get(S.crownId);
  $('crown-card').innerHTML = `
    <div class="species">${esc(c.latin || 'Unidentified')}</div>
    <dl>
      <dt>Tag</dt><dd>${c.tag ?? '–'}${c.tag_shared ? ' (shared by several crowns; no predictions)' : ''}</dd>
      <dt>Model on ${S.date}</dt><dd>flowering ${pct(pred.pf)} · leafless ${pct(pred.pd)}</dd>
      <dt>Labels</dt><dd>${S.crown.labels.length} on ${new Set(S.crown.labels.map((l) => l.date)).size} flights</dd>
      ${c.holdout ? '<dt>Split</dt><dd>test area (labels here are never trained on)</dd>' : ''}
    </dl>`;
  $('label-card').hidden = false;
  $('outline-card').hidden = false;
  $('skip-btn').hidden = S.mode === 'browse' || !taskMatches();
  $('agree-btn').hidden = !(S.mode === 'review' && existingLabel());
  $('o-ok').hidden = false;
  loadForm();

  let info = 'No outline on or before this flight.';
  if (f) {
    const od = f.get('od'), v = f.get('v');
    const own = S.crown.outlines.find((o) => o.date === od);
    const who = !own || own.version === 0 ? 'from STRI\'s crown map'
      : `${own.source === 'confirmed' ? 'checked' : 'edited'} by ${esc(own.user)}`;
    info = od === S.date ? `This flight's own outline, ${who}.`
      : `Inherited from ${od} (${who}); this flight has none of its own yet.`;
  }
  $('outline-info').innerHTML = info;
  $('o-revert').disabled = !(f && f.get('od') === S.date && f.get('v') > 0);
  updateEditButtons();

  const here = S.crown.labels.filter((l) => l.date === S.date);
  $('existing-card').hidden = here.length === 0;
  $('existing').innerHTML = `<table><tr><th>By</th><th>Flowering</th><th>Leaf cover</th><th>Outline</th></tr>${
    here.map((l) => `<tr><td>${esc(l.user)}${l.source === 'paulino_202610' ? ' (unverified)' : ''}</td>
      <td>${esc(l.is_flowering ?? '–')}</td><td>${l.leafing == null ? '–' : Math.round(l.leafing) + '%'}</td>
      <td>${esc(l.segmentation ?? '–')}</td></tr>`).join('')}</table>`;
}

let busy = false;
function once(fn) {
  // Ignore a repeated key or click while the previous action is still saving.
  return async (...args) => {
    if (busy) return;
    busy = true;
    try { await fn(...args); } finally { busy = false; }
  };
}

function existingLabel() {
  // The newest label on this flight that was not made in this tool.
  return S.crown && S.crown.labels.filter(
    (l) => l.date === S.date && l.source !== 'tool').pop();
}

async function saveLabelNow(quick) {
  if (!S.crown) return;
  if (quick === 'agree') {
    const l = existingLabel();
    if (!l || S.mode !== 'review') return;
    Object.assign(S.form, {
      is_flowering: l.is_flowering, flowering_intensity: l.flowering_intensity,
      leafing: l.leafing,
      segmentation: ['good', 'okay', 'bad'].includes(l.segmentation) ? l.segmentation : S.form.segmentation});
  } else if (quick) Object.assign(S.form, {is_flowering: 'no', leafing: 100, segmentation: 'good'});
  const f = S.form;
  if (!f.is_flowering && !f.not_visible && !f.dead) {
    $('save-msg').textContent = 'Choose a flowering answer first (N, M or F).';
    return;
  }
  f.notes = $('f-notes').value;
  await api('/api/label', {
    crown_id: S.crownId, date: S.date, ...f,
    flowering_intensity: f.is_flowering === 'no' ? 0 : f.flowering_intensity,
    seconds: Math.round((performance.now() - S.t0) / 100) / 10,
    task_id: taskMatches() && EVENT_MODES.has(S.mode) ? S.task.id : null});
  const feat = S.feats.get(S.crownId);
  if (feat) { feat.set('nl', (feat.get('nl') || 0) + 1); feat.set('nt', 1); }
  if (EVENT_MODES.has(S.mode) && taskMatches()) {
    await nextTask();
  } else {
    await refreshCrown();
    $('save-msg').textContent = 'Saved.';
    refreshProgress();
  }
}

const saveLabel = once(saveLabelNow);

const skipTask = once(async () => {
  if (!taskMatches()) return;
  await api(`/api/task/${S.task.id}/skipped`, {});
  await nextTask();
});

/* --------------------------------------------------- outline editing */

let interaction = null;

function updateEditButtons() {
  const tool = S.edit && S.edit.tool;
  $('o-edit').classList.toggle('on', tool === 'edit');
  $('o-move').classList.toggle('on', tool === 'move');
  $('o-draw').classList.toggle('on', tool === 'draw');
  $('o-save').disabled = !(S.edit && S.edit.dirty);
  $('o-cancel').disabled = !S.edit;
  $('outline-msg').textContent = !S.edit ? ''
    : tool === 'edit' ? 'Drag a point to move it, click the line to add one, Option-click a point to delete it.'
    : tool === 'move' ? 'Drag the outline to shift it.'
    : tool === 'draw' ? 'Click around the crown; double-click to finish.' : '';
}

function clearInteraction() {
  if (interaction) { map.removeInteraction(interaction); interaction = null; }
}

function startEdit(tool) {
  let f = S.feats.get(S.crownId);
  if (!f && tool !== 'draw') return;
  if (S.edit && S.edit.tool === tool) { clearInteraction(); S.edit.tool = null; updateEditButtons(); return; }
  if (!S.edit) {
    S.edit = {tool, dirty: false,
              original: f ? f.getGeometry().getCoordinates() : null};
  }
  S.edit.tool = tool;
  clearInteraction();
  const markDirty = () => { S.edit.dirty = true; updateEditButtons(); };
  if (tool === 'edit') {
    interaction = new ol.interaction.Modify({features: new ol.Collection([f])});
    interaction.on('modifyend', markDirty);
  } else if (tool === 'move') {
    interaction = new ol.interaction.Translate({features: new ol.Collection([f])});
    interaction.on('translateend', markDirty);
  } else {
    interaction = new ol.interaction.Draw({type: 'Polygon'});
    interaction.on('drawend', (ev) => {
      const coords = ev.feature.getGeometry().getCoordinates();
      if (!f) {
        f = new ol.Feature({geometry: new ol.geom.Polygon(coords)});
        f.setId(S.crownId);
        S.feats.set(S.crownId, f);
        vecSource.addFeature(f);
      } else {
        f.getGeometry().setCoordinates(coords);
      }
      markDirty();
      setTimeout(() => startEdit('edit'), 0);
    });
  }
  map.addInteraction(interaction);
  updateEditButtons();
}

function cancelEdit() {
  if (!S.edit) return;
  const f = S.feats.get(S.crownId);
  if (f && S.edit.original) f.getGeometry().setCoordinates(S.edit.original);
  clearInteraction();
  S.edit = null;
  updateEditButtons();
}

function copyOutline(dir) {
  if (!S.crown) return;
  const own = S.crown.outlines.filter((o) => (dir < 0 ? o.date < S.date : o.date > S.date));
  const src = dir < 0 ? own[own.length - 1] : own[0];
  if (!src) { $('outline-msg').textContent = 'No outline in that direction.'; return; }
  const f = S.feats.get(S.crownId);
  if (!f) return;
  if (!S.edit) S.edit = {tool: null, dirty: false, original: f.getGeometry().getCoordinates()};
  f.getGeometry().setCoordinates([src.c]);
  S.edit.dirty = true;
  updateEditButtons();
  $('outline-msg').textContent = `Copied the outline from ${src.date}. Save to keep it.`;
}

const saveOutline = once(async (confirmOnly) => {
  const f = S.feats.get(S.crownId);
  if (!f) return;
  const coords = f.getGeometry().getCoordinates()[0];
  const task = taskMatches() && S.mode === 'outlines' ? S.task.id : null;
  const r = await api('/api/outline', {
    crown_id: S.crownId, date: S.date, coords, task_id: task,
    source: confirmOnly ? 'confirmed' : 'edited'});
  f.set('od', S.date); f.set('v', r.version);
  clearInteraction();
  S.edit = null;
  if (task) {
    await nextTask();
  } else {
    await refreshCrown();
    $('outline-msg').textContent = confirmOnly ? 'Recorded as checked.' : 'Outline saved.';
  }
});

async function revertOutline() {
  if (!confirm('Discard every edit made in this tool to this crown on this flight?')) return;
  cancelEdit();
  await api('/api/outline/revert', {crown_id: S.crownId, date: S.date});
  const date = S.date;
  S.date = null;
  await setDate(date);
  await refreshCrown();
  vecLayer.changed();
}

/* -------------------------------------------------------------- chart */

const chart = {x0: 0, x1: 1, pad: {l: 34, r: 10, t: 6, b: 32}, hover: null};

function chartGeom() {
  const cv = $('chart'), w = cv.clientWidth, h = cv.clientHeight, p = chart.pad;
  const t0 = Date.parse(S.dates[0].date), t1 = Date.parse(S.dates[S.dates.length - 1].date);
  const X = (d) => p.l + (Date.parse(d) - t0) / (t1 - t0) * (w - p.l - p.r);
  const plotH = h - p.t - p.b;
  const Y = (v) => p.t + (1 - v) * plotH;
  return {cv, w, h, p, X, Y, plotH};
}

function drawChart() {
  const {cv, w, h, p, X, Y, plotH} = chartGeom();
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = '10px system-ui';
  g.textBaseline = 'middle';

  // Grid and y axis.
  g.strokeStyle = '#2e2e2e'; g.fillStyle = '#9c9c9c'; g.lineWidth = 1;
  for (const v of [0, 0.5, 1]) {
    g.beginPath(); g.moveTo(p.l, Y(v) + .5); g.lineTo(w - p.r, Y(v) + .5); g.stroke();
    g.textAlign = 'right'; g.fillText(`${v * 100}%`, p.l - 5, Y(v));
  }
  // Year ticks.
  g.textAlign = 'center';
  const y0 = +S.dates[0].date.slice(0, 4), y1 = +S.dates[S.dates.length - 1].date.slice(0, 4);
  for (let y = y0 + 1; y <= y1; y++) {
    const x = X(`${y}-01-01`);
    g.beginPath(); g.moveTo(x + .5, p.t); g.lineTo(x + .5, p.t + plotH); g.stroke();
    g.fillText(String(y), x, h - 6);
  }
  if (!S.crown) return;

  // Current flight and hovered flight.
  const mark = (date, color) => {
    g.strokeStyle = color; g.beginPath();
    g.moveTo(X(date) + .5, p.t); g.lineTo(X(date) + .5, h - 14); g.stroke();
  };
  if (chart.hover && chart.hover !== S.date) mark(chart.hover, '#5a5a5a');
  mark(S.date, '#efefef');

  // Probability lines.
  for (const [key, color] of [['pd', C2], ['pf', C1]]) {
    g.strokeStyle = color; g.fillStyle = color; g.lineWidth = 2; g.lineJoin = 'round';
    g.beginPath();
    let pen = false;
    for (const r of S.crown.series) {
      if (r[key] == null) { pen = false; continue; }
      const x = X(r.date), y = Y(r[key]);
      if (pen) g.lineTo(x, y); else g.moveTo(x, y);
      pen = true;
    }
    g.stroke();
  }

  // Label tracks under the plot: flowering (row 1), leafless (row 2).
  const rowF = p.t + plotH + 7, rowL = rowF + 9;
  const seen = new Set();
  for (const l of S.crown.labels) {
    const x = X(l.date);
    const key = l.date + (l.is_flowering || '') + (l.leafing < 50);
    if (seen.has(key)) continue;
    seen.add(key);
    const leafless = l.leafing != null && l.leafing < 50;
    if (l.is_flowering === 'yes') {
      g.fillStyle = C1; g.beginPath(); g.arc(x, rowF, 4, 0, 7); g.fill();
    } else if (l.is_flowering === 'maybe') {
      g.strokeStyle = C1; g.lineWidth = 2; g.beginPath(); g.arc(x, rowF, 3, 0, 7); g.stroke();
    } else if (!leafless) {
      g.fillStyle = '#6a6a6a'; g.fillRect(x - 1, rowF - 3, 2, 6);
    }
    if (leafless) { g.fillStyle = C2; g.fillRect(x - 4, rowL - 4, 8, 8); }
  }
}

function chartDateAt(clientX) {
  const {cv, X} = chartGeom();
  const x = clientX - cv.getBoundingClientRect().left;
  let best = null, dist = Infinity;
  for (const d of S.dates) {
    const k = Math.abs(X(d.date) - x);
    if (k < dist) { dist = k; best = d; }
  }
  return best;
}

function chartHover(ev) {
  if (!S.crown) return;
  const d = chartDateAt(ev.clientX);
  chart.hover = d.date;
  drawChart();
  const r = S.crown.series.find((s) => s.date === d.date) || {};
  const labs = S.crown.labels.filter((l) => l.date === d.date);
  const tip = $('tip');
  tip.innerHTML = `<b>${d.date}</b> · ${d.sensor}${d.cog ? '' : ' · no imagery yet'}<br>
    <i class="sw line s1"></i>flowering ${pct(r.pf)}<br>
    <i class="sw line s2"></i>leafless ${pct(r.pd)}${
    labs.map((l) => `<br>${esc(l.user)}: flowering ${esc(l.is_flowering ?? '–')}, leaf cover ${l.leafing == null ? '–' : Math.round(l.leafing) + '%'}`).join('')}`;
  tip.hidden = false;
  const wrap = $('chart-wrap').getBoundingClientRect();
  const x = ev.clientX - wrap.left;
  tip.style.left = `${x + 14 + tip.offsetWidth > wrap.width ? x - tip.offsetWidth - 10 : x + 14}px`;
  tip.style.top = '24px';
}

/* -------------------------------------------------------------- chips */

const tiffs = new Map();

function openTiff(date) {
  if (!tiffs.has(date)) {
    tiffs.set(date, (async () => {
      const tiff = await GeoTIFF.fromUrl(`/cogs/${date}.tif`);
      const n = await tiff.getImageCount();
      const levels = [];
      for (let i = 0; i < n; i++) levels.push(await tiff.getImage(i));
      const [ox, oy] = levels[0].getOrigin();
      return {levels, ox, oy, res: levels[0].getResolution()[0], width: levels[0].getWidth()};
    })());
  }
  return tiffs.get(date);
}

async function drawChip(canvas, date, box, ring) {
  const px = canvas.width;
  const g = canvas.getContext('2d');
  const t = await openTiff(date);
  const want = (box[2] - box[0]) / px;       // meters per chip pixel
  let level = t.levels[0], lres = t.res;
  for (const im of t.levels) {
    const r = t.res * t.width / im.getWidth();
    if (r <= want * 1.01 && r > lres) { level = im; lres = r; }
  }
  const W = level.getWidth(), H = level.getHeight();
  const raw = [(box[0] - t.ox) / lres, (t.oy - box[3]) / lres,
               (box[2] - t.ox) / lres, (t.oy - box[1]) / lres];
  const win = [Math.max(0, Math.floor(raw[0])), Math.max(0, Math.floor(raw[1])),
               Math.min(W, Math.ceil(raw[2])), Math.min(H, Math.ceil(raw[3]))];
  if (win[2] <= win[0] || win[3] <= win[1]) return;
  const rgb = await level.readRGB({window: win, interleave: true});
  const w = win[2] - win[0], h = win[3] - win[1];
  const img = new ImageData(w, h);
  for (let i = 0, j = 0; i < w * h * 3; i += 3, j += 4) {
    img.data[j] = rgb[i]; img.data[j + 1] = rgb[i + 1];
    img.data[j + 2] = rgb[i + 2]; img.data[j + 3] = 255;
  }
  if (canvas.dataset.key !== `${S.crownId}|${date}`) return;   // superseded
  const tmp = document.createElement('canvas');
  tmp.width = w; tmp.height = h;
  tmp.getContext('2d').putImageData(img, 0, 0);
  const k = px / (raw[2] - raw[0]);
  g.imageSmoothingEnabled = true;
  g.drawImage(tmp, (win[0] - raw[0]) * k, (win[1] - raw[1]) * k, w * k, h * k);
  if (ring) {
    const m = px / (box[2] - box[0]);
    g.beginPath();
    ring.forEach(([x, y], i) => {
      const cx = (x - box[0]) * m, cy = (box[3] - y) * m;
      if (i) g.lineTo(cx, cy); else g.moveTo(cx, cy);
    });
    g.closePath();
    g.strokeStyle = 'rgba(0,0,0,.7)'; g.lineWidth = 3.5; g.stroke();
    g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.stroke();
  }
}

function outlineOn(date) {
  // The crown's outline in force on a flight: its own, or the latest earlier.
  let best = null;
  for (const o of S.crown.outlines) if (o.date <= date) best = o;
  return best || S.crown.outlines[0] || null;
}

function renderChips() {
  const wrap = $('chips');
  wrap.innerHTML = '';
  if (!S.crown) return;
  const withImg = S.dates.filter((d) => d.cog).map((d) => d.date);
  const at = withImg.indexOf(S.date);
  const from = Math.max(0, (at < 0 ? 0 : at) - CHIPS_EACH_SIDE);
  const show = withImg.slice(from, from + 2 * CHIPS_EACH_SIDE + 1);
  // One square frame for every chip, around the current outline.
  const here = outlineOn(S.date);
  if (!here) return;
  const xs = here.c.map((c) => c[0]), ys = here.c.map((c) => c[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const half = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 0.65 + 1;
  const box = [cx - half, cy - half, cx + half, cy + half];
  const dpr = window.devicePixelRatio || 1;
  for (const date of show) {
    const r = S.crown.series.find((s) => s.date === date) || {};
    const lab = S.crown.labels.filter((l) => l.date === date);
    const div = document.createElement('div');
    div.className = `chip${date === S.date ? ' current' : ''}`;
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = Math.round(CHIP_PX * dpr);
    canvas.dataset.key = `${S.crownId}|${date}`;
    div.append(canvas);
    const cap = document.createElement('div');
    cap.className = 'cap';
    cap.textContent = `${date}${lab.length ? ' ●' : ''}`;
    cap.title = lab.length ? 'Has a label' : '';
    const sub = document.createElement('div');
    sub.className = 'cap';
    sub.textContent = `F ${pct(r.pf)} · L ${pct(r.pd)}`;
    sub.title = 'Model: flowering probability · leafless probability';
    div.append(cap, sub);
    div.onclick = () => goTo(S.crownId, date, {keepView: true});
    wrap.append(div);
    const o = outlineOn(date);
    drawChip(canvas, date, box, o && o.c).catch((e) => console.warn('chip', date, e));
  }
  const cur = wrap.querySelector('.current');
  if (cur) cur.scrollIntoView({inline: 'center', block: 'nearest'});
}

/* ----------------------------------------------------------- dialogs */

function showDialog(html) {
  $('dialog-body').innerHTML = html;
  $('dialog').hidden = false;
}

async function showStats() {
  const s = await api('/api/stats');
  const row = (cells, tag = 'td') => `<tr>${cells.map((c) => `<${tag}>${esc(c)}</${tag}>`).join('')}</tr>`;
  showDialog(`
    <h2>Progress</h2>
    <p class="muted">${s.flights} of ${S.dates.length} flights have imagery in the tool.
      Deployed model: ${esc(S.cfg.model)}.</p>
    <h3>Queues</h3>
    <table>${row(['Queue', 'Open', 'Done', 'Skipped'], 'th')}${
      Object.entries(s.queues).map(([q, v]) => row([q, v.open || 0, v.done || 0, v.skipped || 0])).join('')}</table>
    <h3>Open tasks by reason</h3>
    <table>${row(['Queue', 'Chosen because', 'Tasks'], 'th')}${
      s.reasons.map((r) => row([r.queue, REASONS[r.reason] || r.reason, r.n])).join('')}</table>
    <h3>People</h3>
    <table>${row(['Name', 'Role', 'Labels', 'Outline saves'], 'th')}${
      s.users.map((u) => row([u.name, u.role, u.labels, u.outline_edits])).join('')}</table>
    <h3>All labels</h3>
    <table>${row(['Source', 'Labels'], 'th')}${
      Object.entries(s.labelsBySource).map(([k, v]) => row([k, v])).join('')}</table>
    ${S.cfg.role === 'admin' ? '<button id="rebuild-btn">Rebuild queues from current predictions</button>' : ''}`);
  const b = $('rebuild-btn');
  if (b) b.onclick = async () => {
    b.disabled = true; b.textContent = 'Rebuilding…';
    await api('/api/queue/rebuild', {});
    await showStats();
    if (S.mode !== 'browse') nextTask();
  };
}

function showHelp() {
  const keys = [
    ['N / M / F', 'Flowering: no / maybe / yes'],
    ['1 2 3 4 5', 'Leaf cover 0 / 25 / 50 / 75 / 100%'],
    ['G / O / B', 'Outline fit: good / okay / bad'],
    ['Enter', 'Save (and go to the next task in a queue)'],
    ['Space', 'Save as "no event": not flowering, 100% leaf cover, outline good'],
    ['S', 'Skip this task'],
    ['← / →', 'Previous / next flight with imagery'],
    ['Z / 1:1 button / 0', 'Zoom to crown / full resolution / whole plot'],
    ['A', 'Disagreements: save the existing label as your own answer'],
    ['H', 'Hide or show outlines'],
    ['E / V / R', 'Outline: edit points / move / redraw'],
    ['Esc', 'Cancel the outline edit'],
  ];
  showDialog(`<h2>Keyboard shortcuts</h2><table>${
    keys.map(([k, t]) => `<tr><td><kbd>${k}</kbd></td><td>${t}</td></tr>`).join('')}</table>
    <p class="muted">Scroll to zoom the map; you can zoom past full resolution.
    Click any crown to select it. Click the chart or a thumbnail to change flight.</p>`);
}

function showLogin() { $('login').hidden = false; $('login-name').focus(); }

/* ------------------------------------------------------------ wiring */

function segHandler(id, apply) {
  $(id).addEventListener('click', (ev) => {
    const b = ev.target.closest('button');
    if (b && S.form) { apply(b.dataset.v); syncForm(); }
  });
}

function wire() {
  $('mode').addEventListener('click', (ev) => {
    const b = ev.target.closest('button');
    if (b) setMode(b.dataset.mode);
  });
  segHandler('f-flowering', (v) => { S.form.is_flowering = v; });
  segHandler('f-leafing', (v) => { S.form.leafing = +v; });
  segHandler('f-seg', (v) => { S.form.segmentation = v; });
  $('f-intensity').oninput = (e) => { S.form.flowering_intensity = +e.target.value; syncForm(); };
  $('f-notvisible').onchange = (e) => { S.form.not_visible = e.target.checked; };
  $('f-dead').onchange = (e) => { S.form.dead = e.target.checked; };
  $('save-btn').onclick = () => saveLabel(false);
  $('quick-btn').onclick = () => saveLabel(true);
  $('skip-btn').onclick = skipTask;
  $('agree-btn').onclick = () => saveLabel('agree');
  $('o-edit').onclick = () => startEdit('edit');
  $('o-move').onclick = () => startEdit('move');
  $('o-draw').onclick = () => startEdit('draw');
  $('o-prev').onclick = () => copyOutline(-1);
  $('o-next').onclick = () => copyOutline(1);
  $('o-save').onclick = () => saveOutline(false);
  $('o-ok').onclick = () => saveOutline(true);
  $('o-cancel').onclick = cancelEdit;
  $('o-revert').onclick = revertOutline;
  $('prev-date').onclick = () => stepDate(-1);
  $('next-date').onclick = () => stepDate(1);
  $('date-select').onchange = (e) => goTo(S.crownId, e.target.value, {keepView: true});
  $('color-by').onchange = (e) => { S.colorBy = e.target.value; updateLegend(); vecLayer.changed(); };
  $('fit-crown').onclick = fitCrown;
  $('fit-native').onclick = fitNative;
  $('fit-plot').onclick = fitPlot;
  $('stats-btn').onclick = showStats;
  $('help-btn').onclick = showHelp;
  $('dialog-close').onclick = () => { $('dialog').hidden = true; };
  $('dialog').onclick = (e) => { if (e.target === $('dialog')) $('dialog').hidden = true; };
  $('user-btn').onclick = async () => {
    if (confirm('Sign out?')) { await api('/api/logout', {}); location.reload(); }
  };
  $('login-form').onsubmit = async (e) => {
    e.preventDefault();
    await api('/api/login', {name: $('login-name').value});
    location.reload();
  };
  const cv = $('chart');
  cv.onmousemove = chartHover;
  cv.onmouseleave = () => { chart.hover = null; $('tip').hidden = true; drawChart(); };
  cv.onclick = (ev) => { const d = chartDateAt(ev.clientX); if (d) goTo(S.crownId, d.date, {keepView: true}); };
  window.addEventListener('resize', () => { drawChart(); });

  document.addEventListener('keydown', (ev) => {
    if (ev.target.matches('input[type=text], input:not([type]), textarea, select') || ev.metaKey || ev.ctrlKey) return;
    if (!$('dialog').hidden || !$('login').hidden) {
      if (ev.key === 'Escape') $('dialog').hidden = true;
      return;
    }
    const k = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
    const form = (patch) => { if (S.form) { Object.assign(S.form, patch); syncForm(); } };
    const actions = {
      n: () => form({is_flowering: 'no'}), m: () => form({is_flowering: 'maybe'}),
      f: () => form({is_flowering: 'yes'}),
      1: () => form({leafing: 0}), 2: () => form({leafing: 25}), 3: () => form({leafing: 50}),
      4: () => form({leafing: 75}), 5: () => form({leafing: 100}),
      g: () => form({segmentation: 'good'}), o: () => form({segmentation: 'okay'}),
      b: () => form({segmentation: 'bad'}),
      Enter: () => saveLabel(false), ' ': () => saveLabel(true), s: skipTask,
      a: () => saveLabel('agree'),
      ArrowLeft: () => stepDate(-1), ArrowRight: () => stepDate(1),
      z: fitCrown, 0: fitPlot,
      h: () => { $('color-by').value = S.colorBy = S.colorBy === 'off' ? 'plain' : 'off'; updateLegend(); vecLayer.changed(); },
      e: () => startEdit('edit'), v: () => startEdit('move'), r: () => startEdit('draw'),
      Escape: cancelEdit,
    };
    if (S.edit && S.edit.tool === 'draw' && k !== 'Escape') return;
    if (actions[k]) { ev.preventDefault(); actions[k](); }
  });
}

async function main() {
  wire();
  S.cfg = await (await fetch('/api/config')).json();
  if (!S.cfg.user) { showLogin(); return; }
  S.dates = S.cfg.dates;
  $('user-btn').textContent = `${S.cfg.user}${S.cfg.role === 'admin' ? ' (admin)' : ''}`;
  $('date-select').innerHTML = S.dates.map(
    (d) => `<option value="${d.date}"${d.cog ? '' : ' disabled'}>${d.date} · ${d.sensor}${d.cog ? '' : ' (no imagery yet)'}</option>`).join('');
  fitPlot();
  drawChart();
  const first = S.dates.find((d) => d.cog) || S.dates[0];
  await setDate(first.date);
  await setMode('events');
  refreshProgress();
}

main().catch((e) => { console.error(e); });
