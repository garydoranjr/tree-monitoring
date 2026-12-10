/* Results viewer: the drone classifier, the temporal Planet model and the
 * manual labels, crown by crown.
 *
 * Everything is a static file: the per-crown series and outlines in
 * /results-data/<run>/data.json (portal/results/build.py), the drone mosaics
 * as cloud-optimized GeoTIFFs (/cogs/<date>.tif, shared with the labeling
 * tool) and one image per Planet scene and layer (/planet/<run>/<scene>/).
 * The page shell and map helpers are shared: ../shared/shell.js, map.js.
 */
'use strict';

const MIN_PX = 64, POS_EVENT = 25, MIN_OBS = 5;
const NEAR_MS = 10 * 864e5;
// Sequential one-hue ramp (light -> dark blue) for a probability on the map.
const RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];
const MAN_COL = {both: '#9887ef', flower: COLORS.flowering, leafless: COLORS.leafless,
                 maybe: '#9dc8f7', none: '#8a8a8a'};
const DIS_COL = {both: '#0aac23', neither: '#8a8a8a', drone: '#d28e05', manual: '#e24d8b'};
// What a crown's color on the map means, in the current language.
const classText = (mode, k) => t(`res.class.${mode}.${k}`);

let D, SC, C, byTag, spMap, sceneVals, droneT, sceneT, HAS_LABELS;
const cur = {sp: null, tag: null, mode: 'species', date: null, droneI: null, sceneI: null};
const feats = new Map();
let nativeRes = null;

/* --------------------------------------------------------------- data */

function prepare(data) {
  D = data; SC = D.scenes; C = D.crowns;
  // Values are ints 0-100, -1 missing. e: event probability 1 - (1-f)(1-d).
  for (const c of C) {
    if (c.f) c.e = c.f.map((f, i) => (f < 0 || c.d[i] < 0) ? -1
      : Math.round(100 * (1 - (1 - f / 100) * (1 - c.d[i] / 100))));
    c.nEvents = c.e ? c.e.filter((v) => v > 50).length : 0;
    c.lmap = new Map((c.li || []).map((d, k) => [d, k]));
    c.nLab = c.li ? c.li.length : 0;
  }
  HAS_LABELS = C.some((c) => c.nLab);
  byTag = new Map(C.map((c) => [c.tag, c]));
  sceneVals = SC.date.map(() => new Map());
  for (const c of C) if (c.ps) c.ps.forEach((s, i) => sceneVals[s].set(c.tag, i));
  spMap = new Map();
  for (const c of C) {
    const s = spMap.get(c.sp) || {name: c.sp, crowns: [], events: 0};
    s.crowns.push(c); if (c.px >= MIN_PX) s.events += c.nEvents; spMap.set(c.sp, s);
  }
  const tms = (s) => new Date(`${s}T00:00:00Z`).getTime();
  droneT = D.droneDates.map(tms); sceneT = SC.date.map(tms);
}

// Manual label of a crown on a flight: null when not labeled.
function manualAt(c, di) {
  const k = c.lmap.get(di); if (k == null) return null;
  const fl = c.lf[k], leaf = c.ll[k];
  return {fl, leaf, flower: fl === 2, leafless: leaf >= 0 && leaf < 50,
          event: fl === 2 || (leaf >= 0 && leaf < 50), src: c.lsrc[k], train: c.ltr[k]};
}
function manualClass(c, di) {
  const m = manualAt(c, di); if (!m) return null;
  return m.flower && m.leafless ? 'both' : m.flower ? 'flower' : m.leafless ? 'leafless'
    : m.fl === 1 ? 'maybe' : 'none';
}
function disagreeClass(c, di) {
  const m = manualAt(c, di); if (!m || !c.e || c.e[di] < 0) return null;
  const dr = c.e[di] > 50;
  return dr && m.event ? 'both' : dr ? 'drone' : m.event ? 'manual' : 'neither';
}
const minClear = () => +$('minclear').value;
const isPlanet = () => cur.mode === 'planet' || cur.mode === 'planetcov';
const isManual = () => cur.mode === 'manual' || cur.mode === 'disagree';
const mapClass = (c) => (cur.mode === 'manual' ? manualClass : disagreeClass)(c, cur.droneI);
function mapValue(c) {
  if (cur.mode === 'drone' && cur.droneI != null) {
    const v = c.e ? c.e[cur.droneI] : -1; return v < 0 ? null : v;
  }
  if (isPlanet() && cur.sceneI != null) {
    const i = sceneVals[cur.sceneI].get(c.tag);
    if (i == null || c.pc[i] < minClear()) return null;
    const v = cur.mode === 'planet' ? c.pm[i] : c.pp[i];
    return v < 0 ? 0 : v;
  }
  return null;
}

/* ---------------------------------------------------------------- map */

const {proj, cachedStyle, selectedStyle} = CrownMap;
const droneLayer = new ol.layer.WebGLTile({});
const planetLayers = {};
for (const k of ['rgb', 'cloud', 'score']) planetLayers[k] = new ol.layer.Image({visible: false});
const vecSource = new ol.source.Vector();
const vecLayer = new ol.layer.Vector({source: vecSource, style: crownStyle});
const view = CrownMap.makeView();
const map = new ol.Map({
  target: 'map', view,
  layers: [droneLayer, planetLayers.rgb, planetLayers.cloud, planetLayers.score, vecLayer]});
map.addControl(new ol.control.ScaleLine({units: 'metric', minWidth: 90}));

function hex(h) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function rampRgb(v) {
  const x = Math.max(0, Math.min(1, v / 100)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x)), t = x - i;
  const a = hex(RAMP[i]), b = hex(RAMP[i + 1]);
  return a.map((u, k) => Math.round(u + (b[k] - u) * t));
}
const fillOp = () => +$('fillop').value;
const rgba = (rgb, a) => `rgba(${rgb.join(',')},${a.toFixed(2)})`;
const LINE = 'rgba(255,255,255,.7)', FAINT = 'rgba(255,255,255,.3)';

function crownStyle(f) {
  const c = f.get('c');
  // The selected crown is never filled, so the image under it stays visible.
  if (c.tag === cur.tag) return selectedStyle;
  if (cur.mode === 'off') return null;
  const rgb = crownRgb(c);
  if (rgb) return cachedStyle(LINE, 1, rgba(rgb, fillOp()));
  return cachedStyle(cur.mode === 'plain' ? LINE : FAINT, 1);
}
function crownRgb(c) {
  if (cur.mode === 'species') {
    return (cur.sp === '__all' || c.sp === cur.sp) ? hex(COLORS.flowering) : null;
  }
  if (isManual()) {
    const k = cur.droneI != null ? mapClass(c) : null;
    return k == null ? null : hex((cur.mode === 'manual' ? MAN_COL : DIS_COL)[k]);
  }
  if (cur.mode === 'drone' || isPlanet()) {
    const v = mapValue(c);
    return v == null ? null : rampRgb(v);
  }
  return null;
}
function buildFeatures() {
  const [ox, oy] = D.origin;
  for (const c of C) {
    if (!c.path) continue;
    // "M x,y x,y ...Z" per polygon, in meters right and down from the origin.
    const polys = c.path.split('M').filter(Boolean).map((part) => {
      const ring = part.replace('Z', '').trim().split(' ').map((p) => {
        const [x, y] = p.split(',').map(Number);
        return [ox + x, oy - y];
      });
      ring.push(ring[0]);
      return [ring];
    });
    const f = new ol.Feature({geometry: new ol.geom.MultiPolygon(polys), c});
    f.setId(c.tag);
    feats.set(c.tag, f);
  }
  vecSource.addFeatures([...feats.values()]);
}

// The base image is a row of buttons; give it the `value` of a select.
Object.defineProperty($('imglayer'), 'value', {
  get() { return this.querySelector('button.on').dataset.value; },
  set(v) {
    for (const b of this.querySelectorAll('button')) b.classList.toggle('on', b.dataset.value === v);
  },
});
const imgLayer = () => $('imglayer').value;
const wantScore = () => $('lscore').checked;
const wantCloud = () => $('lcloud').checked;
const planetOn = () => imgLayer() === 'planet' || wantScore() || wantCloud();
const shownUrl = {};

function setPlanet(key, on) {
  const layer = planetLayers[key];
  const scene = on && cur.sceneI != null ? SC.name[cur.sceneI] : null;
  layer.setVisible(!!scene);
  if (!scene) return;
  const url = `${D.planetBase}/${scene}/${key}.webp`;
  if (shownUrl[key] === url) return;
  shownUrl[key] = url;
  layer.setSource(new ol.source.ImageStatic({
    url, imageExtent: D.grid, projection: proj, interpolate: false}));
}

function drawImagery() {
  const flight = imgLayer() === 'drone' && cur.droneI != null ? D.droneDates[cur.droneI] : null;
  droneLayer.setVisible(!!flight);
  if (flight && shownUrl.drone !== flight) {
    shownUrl.drone = flight;
    nativeRes = null;
    const src = CrownMap.droneSource(flight);
    droneLayer.setSource(src);
    src.getView().then((v) => {
      if (droneLayer.getSource() !== src) return;
      nativeRes = Math.min(...v.resolutions);
      updateDateLabel();
    });
  }
  setPlanet('rgb', imgLayer() === 'planet');
  setPlanet('cloud', wantCloud());
  setPlanet('score', wantScore());
  $('fit-native').disabled = !flight;
}

function drawLegend() {
  const sw = (col, text) => `<span><span class="swatch" style="background:${col}"></span>${text}</span>`;
  let html = '';
  if (cur.mode === 'species') {
    html = sw(COLORS.flowering, cur.sp === '__all' ? esc(t('res.allSpeciesLower')) : esc(cur.sp));
  } else if (isManual()) {
    const cols = cur.mode === 'manual' ? MAN_COL : DIS_COL, n = {};
    if (cur.droneI != null) for (const c of C) { const k = mapClass(c); if (k) n[k] = (n[k] || 0) + 1; }
    html = Object.entries(cols).map(([k, col]) =>
      sw(col, `${esc(classText(cur.mode, k))} (${n[k] || 0})`)).join('')
      + `<span class="muted">${esc(t('res.legend.noLabel'))}</span>`;
  } else if (cur.mode === 'drone' || isPlanet()) {
    html = `<span>0<span class="ramp" style="background:linear-gradient(90deg,${RAMP.join(',')})"></span>1</span>`
      + `<span class="muted">${esc(t(cur.mode === 'drone' ? 'res.legend.notFlown' : 'res.legend.cloudy'))}</span>`;
  }
  $('map-legend').innerHTML = html;
}

function drawMap() {
  vecLayer.changed();
  drawLegend();
  updateDateLabel();
  drawImagery();
}

function fitCrown() {
  const f = feats.get(cur.tag);
  if (f) view.fit(f.getGeometry(), {padding: [90, 90, 90, 90], duration: 150, maxZoom: 30});
}
function fitNative() {
  if (!nativeRes) return;
  const f = feats.get(cur.tag);
  view.animate({resolution: nativeRes / (window.devicePixelRatio || 1),
                center: f ? ol.extent.getCenter(f.getGeometry().getExtent()) : view.getCenter(),
                duration: 150});
}
function fitPlot() { view.fit(vecSource.getExtent(), {padding: [95, 20, 45, 20], duration: 150}); }

map.on('singleclick', (ev) => {
  const f = CrownMap.smallestAt(map, ev.pixel, vecLayer);
  if (f) selectCrown(f.getId(), true);
});
map.on('pointermove', (ev) => {
  const tip = $('map-tip');
  const f = ev.dragging ? null : CrownMap.smallestAt(map, ev.pixel, vecLayer);
  if (!f) { tip.hidden = true; return; }
  const c = f.get('c');
  let extra = '';
  if (isManual()) {
    const k = cur.droneI != null ? mapClass(c) : null;
    extra = `<br>${esc(k ? classText(cur.mode, k) : t('res.noManualLabel'))}`;
  } else if (cur.mode === 'drone' || isPlanet()) {
    const v = mapValue(c);
    extra = `<br>${v == null ? esc(t('res.noData')) : (v / 100).toFixed(2)}`;
  }
  tip.innerHTML = `<b>${c.tag}</b> <i>${esc(c.sp)}</i> <span class="muted">(${c.mn ? `${esc(c.mn)}, ` : ''}${esc(t('res.planetPx', {n: c.px}))})</span>${extra}`;
  tip.hidden = false;
  const w = $('map-wrap').clientWidth;
  tip.style.left = `${Math.min(ev.pixel[0] + 14, w - tip.offsetWidth - 6)}px`;
  tip.style.top = `${ev.pixel[1] + 14}px`;
});
map.getViewport().addEventListener('mouseleave', () => { $('map-tip').hidden = true; });

/* ---------------------------------------------------- crown selection */

function fillSpecies() {
  const species = [...spMap.values()].sort((a, b) => b.events - a.events);
  $('species').innerHTML = `<option value="__all">${esc(t('res.allSpecies'))}</option>` + species.map((s) =>
    `<option value="${esc(s.name)}">${esc(s.name)} (${esc(t('res.speciesCounts', {crowns: s.crowns.length, events: s.events}))})</option>`).join('');
  return species;
}
function fillCrowns() {
  let list = cur.sp === '__all' ? C : spMap.get(cur.sp).crowns;
  if ($('onlylab').checked) {
    const lab = list.filter((c) => c.nLab); if (lab.length) list = lab;
  }
  const sorted = [...list].sort((a, b) => b.nEvents - a.nEvents || b.px - a.px);
  $('crown').innerHTML = sorted.map((c) =>
    `<option value="${c.tag}">${c.tag} · ${c.px} px · ${esc(t('res.droneEventsN', {n: c.nEvents}))}`
    + `${c.nLab ? ` · ${esc(t('res.labelsN', {n: c.nLab}))}` : ''}</option>`).join('');
  return sorted;
}

function selectCrown(tag, fromMap) {
  const c = byTag.get(tag); if (!c) return;
  if (cur.sp !== '__all' && c.sp !== cur.sp) {
    cur.sp = c.sp; $('species').value = c.sp; fillCrowns();
  }
  cur.tag = tag; $('crown').value = String(tag);
  history.replaceState(null, '', `#${tag}`);
  renderSide(c);
  drawMap(); drawPlot();
  if (!fromMap) fitCrown();
}

function renderSide(c) {
  const nP = c.ps ? c.pp.filter((v, i) => c.pc[i] >= minClear() && v >= POS_EVENT).length : 0;
  const nObs = c.ps ? c.pc.filter((v) => v >= minClear()).length : 0;
  const flight = cur.droneI != null ? D.droneDates[cur.droneI] : D.droneDates[D.droneDates.length - 1];
  $('crown-card').innerHTML = `
    <div class="species">${esc(c.sp)}</div>
    <dl>
      <dt>${esc(t('common.tag'))}</dt><dd>${c.tag}${c.mn ? ` <span class="muted">(${esc(c.mn)})</span>` : ''}</dd>
      <dt>${esc(t('res.size'))}</dt><dd>${esc(t('res.sizeValue', {px: c.px, m2: (c.px * 0.5625).toFixed(0)}))}${
        c.px < MIN_PX ? ` <span class="warn">${esc(t('res.belowMin', {n: MIN_PX}))}</span>` : ''}</dd>
      <dt>${esc(t('res.droneEvents'))}</dt><dd>${esc(t('res.ofFlights', {a: c.nEvents, n: c.e ? c.e.filter((v) => v >= 0).length : 0}))}</dd>
      <dt>${esc(t('res.planetEvents'))}</dt><dd>${esc(t('res.ofClearScenes', {a: nP, n: nObs}))}</dd>
      <dt>${esc(t('res.manualLabels'))}</dt><dd>${esc(c.nLab ? t('res.onFlights', {n: c.nLab}) : t('res.noneLabels'))}</dd>
    </dl>
    ${Shell.can('labeling') ? `<p style="margin-top:8px"><a href="/labeling/#tag=${c.tag}&date=${flight}">${esc(t('res.openInLabeling'))}</a></p>` : ''}`;
  $('agree-card').hidden = !c.nLab;
  if (c.nLab) $('agree').innerHTML = manualSummary(c);
}

// Agreement of the drone calls, and of the Planet calls within 10 days, with
// the crown's manual labels.
function manualSummary(c) {
  let nF = 0, nL = 0, hitF = 0, hitL = 0, faF = 0, faL = 0, nNoF = 0, nNoL = 0;
  let nEv = 0, pSeen = 0, pHit = 0, nPaul = 0, nTrain = 0;
  c.li.forEach((di) => {
    const m = manualAt(c, di); nPaul += m.src; nTrain += m.train;
    const f = c.f ? c.f[di] : -1, d = c.d ? c.d[di] : -1;
    if (f >= 0 && m.fl !== 1) { if (m.flower) { nF++; if (f > 50) hitF++; } else { nNoF++; if (f > 50) faF++; } }
    if (d >= 0 && m.leaf >= 0) { if (m.leafless) { nL++; if (d > 50) hitL++; } else { nNoL++; if (d > 50) faL++; } }
    if (m.event && c.ps) {
      nEv++;
      let seen = false, hit = false;
      c.ps.forEach((s, i) => {
        if (c.pc[i] >= minClear() && Math.abs(sceneT[s] - droneT[di]) <= NEAR_MS) {
          seen = true; if (c.pp[i] >= POS_EVENT) hit = true; }
      });
      if (seen) { pSeen++; if (hit) pHit++; }
    }
  });
  const notes = [];
  if (nPaul) notes.push(t('res.agree.paulino', {n: nPaul}));
  if (nTrain) notes.push(t('res.agree.train', {n: nTrain}));
  const of = (a, b) => esc(t('common.aOfB', {a, b})), inn = (a, b) => esc(t('res.agree.aInB', {a, b}));
  return `<table>
      <tr><th>${esc(t('res.agree.model'))}</th><th>${esc(t('res.agree.found'))}</th><th>${esc(t('res.agree.false'))}</th></tr>
      <tr><td>${esc(t('common.flowering'))}</td><td>${of(hitF, nF)}</td><td>${inn(faF, nNoF)}</td></tr>
      <tr><td>${esc(t('common.leafless'))}</td><td>${of(hitL, nL)}</td><td>${inn(faL, nNoL)}</td></tr>
    </table>
    <p>${esc(t('res.agree.planet', {hit: pHit, seen: pSeen, all: nEv}))}</p>
    ${notes.length ? `<p class="muted">${esc(notes.join('; '))}.</p>` : ''}`;
}

/* --------------------------------------------------------------- date */

function nearest(arr, t) {
  let b = 0;
  for (let i = 1; i < arr.length; i++) if (Math.abs(arr[i] - t) < Math.abs(arr[b] - t)) b = i;
  return b;
}
// The series the ◀ ▶ buttons step: the crown coloring's, else the image layer's.
function series() {
  if (cur.mode === 'drone' || isManual()) return 'drone';
  if (isPlanet()) return 'planet';
  if (imgLayer() === 'drone') return 'drone';
  if (planetOn()) return 'planet';
  return 'drone';
}
function setDate(dateStr, sceneI) {
  const t = new Date(`${dateStr.slice(0, 10)}T00:00:00Z`).getTime();
  cur.droneI = nearest(droneT, t);
  cur.sceneI = sceneI != null ? sceneI : nearest(sceneT, t);
  cur.date = series() === 'planet' ? SC.date[cur.sceneI] : D.droneDates[cur.droneI];
}
const CAMERA = {phantom: 'DJI Phantom 4 Pro', mavic: 'DJI Mavic 3M'};
const daysAway = (n) => t('res.daysAway', {n});
function updateDateLabel() {
  // The date alone; what the image is and how far to trust it go in the
  // (i) beside it, which turns into a warning for a Planet scene whose
  // geometry is in doubt.
  const flight = D.droneDates[cur.droneI], i = cur.sceneI;
  const stepsPlanet = series() === 'planet';
  $('curdate').textContent = stepsPlanet ? SC.date[i] : flight;
  $('curdate').title = t(stepsPlanet ? 'res.sceneDate' : 'res.flightDate');
  const sections = [], cautions = [];
  const sensor = flight > D.phantomEnd ? 'mavic' : 'phantom';
  const rows = [[t('common.date'), flight], [t('common.camera'), `${CAMERA[sensor]} (${sensor})`]];
  if (nativeRes && imgLayer() === 'drone') rows.push([t('common.pixelSize'), `${(nativeRes * 100).toFixed(1)} cm`]);
  sections.push({title: t('common.droneFlight'), rows});
  if (planetOn() || isPlanet()) {
    const aligned = !SC.aligned || SC.aligned[i];
    sections.push({title: t('res.planetScene'), rows: [
      [t('common.date'), SC.date[i]],
      [t('res.info.scene'), SC.name[i]],
      [t('res.info.nearestFlight'), daysAway(SC.ddrone[i])],
      [t('res.info.nearestTraining'), `${daysAway(SC.dtrain[i])}${SC.env[i] ? '' : t('res.info.outsideTraining')}`],
      [t('res.info.crownScores'), t(SC.coreg[i] ? 'res.info.coreg' : 'res.info.notCoreg')],
      [t('res.info.image'), !aligned ? t('res.info.notAligned')
        : `${t('res.info.aligned')}${SC.moved && SC.moved[i] ? t('res.info.moved', {m: SC.moved[i]}) : ''}`],
    ]});
    // coreg: the apply run's verdict, which the crown scores rest on.
    // aligned: whether the image layers were registered to the drone mosaic.
    if (!SC.coreg[i]) {
      cautions.push(t('res.caution.coreg'));
    }
    if (!aligned) {
      cautions.push(t('res.caution.aligned'));
    }
  }
  Shell.setInfo('date-info', sections, cautions);
  for (const b of $('imglayer').querySelectorAll('button')) {
    b.title = {drone: t('res.layerTitle.drone', {date: flight}),
               planet: t('res.layerTitle.planet', {date: SC.date[i]}),
               none: t('res.layerTitle.none')}[b.dataset.value];
  }
}
function step(dir) {
  // The other series follows to its nearest date, so both image layers stay
  // on the current date.
  if (series() === 'drone') {
    cur.droneI = Math.max(0, Math.min(D.droneDates.length - 1, cur.droneI + dir));
    cur.date = D.droneDates[cur.droneI];
    cur.sceneI = nearest(sceneT, droneT[cur.droneI]);
  } else {
    cur.sceneI = Math.max(0, Math.min(SC.date.length - 1, cur.sceneI + dir));
    cur.date = SC.date[cur.sceneI];
    cur.droneI = nearest(droneT, sceneT[cur.sceneI]);
  }
  renderSide(byTag.get(cur.tag));
  drawMap(); drawPlot();
}

/* --------------------------------------------------------------- plot */

// Scenes without a single detection plot as 0 for every crown; hidden unless asked.
const sceneShown = (s) => $('showempty').checked || !SC.ndet || SC.ndet[s] > 0;
function speciesShares(sp) {
  const crowns = (sp === '__all' ? C : spMap.get(sp).crowns).filter((c) => c.px >= MIN_PX);
  const dn = D.droneDates.map(() => [0, 0]);
  for (const c of crowns) if (c.e) c.e.forEach((v, i) => { if (v >= 0) { dn[i][1]++; if (v > 50) dn[i][0]++; } });
  const pn = SC.date.map(() => [0, 0]);
  for (const c of crowns) if (c.ps) c.ps.forEach((s, i) => {
    if (c.pc[i] >= minClear() && sceneShown(s)) { pn[s][1]++; if (c.pp[i] >= POS_EVENT) pn[s][0]++; }
  });
  return {dn, pn};
}

function drawPlot() {
  const ts = $('ts');
  const c = byTag.get(cur.tag);
  if (!c) return;
  const traces = [];
  const dd = D.droneDates;
  const P = COLORS.planet, F = COLORS.flowering, L = COLORS.leafless, N = COLORS.neutral, G = COLORS.muted;
  if (c.e) {
    const v = (a) => a.map((x) => (x < 0 ? null : x / 100));
    traces.push({x: dd, y: v(c.e), name: t('res.trace.event'), mode: 'lines+markers',
      line: {color: N, width: 2}, marker: {size: 4}, connectgaps: true,
      hovertemplate: `%{x}<br>${t('res.hover.event')} %{y:.2f}<extra></extra>`});
    traces.push({x: dd, y: v(c.f), name: t('res.trace.flowering'), mode: 'lines',
      line: {color: F, width: 2}, connectgaps: true,
      hovertemplate: `%{x}<br>${t('common.pFlowering')} %{y:.2f}<extra></extra>`});
    traces.push({x: dd, y: v(c.d), name: t('res.trace.leafless'), mode: 'lines',
      line: {color: L, width: 2}, connectgaps: true,
      hovertemplate: `%{x}<br>${t('common.pLeafless')} %{y:.2f}<extra></extra>`});
  }
  if (c.ps) {
    // Two series, so the legend says what an open circle is: scenes the
    // Planet run coregistered, and scenes it could not (scores read off-crown).
    const groups = {yes: [], no: []};
    c.ps.forEach((s, i) => {
      if (c.pc[i] >= minClear() && sceneShown(s)) groups[SC.coreg[s] ? 'yes' : 'no'].push(i);
    });
    for (const [key, name, symbol] of [
      ['yes', t('res.trace.planet'), 'circle'],
      ['no', t('res.trace.planetNoCoreg'), 'circle-open']]) {
      const idx = groups[key];
      traces.push({x: idx.map((i) => SC.date[c.ps[i]]), y: idx.map((i) => (c.pm[i] < 0 ? 0 : c.pm[i] / 100)),
        name, mode: 'markers', isPlanet: true,
        customdata: idx.map((i) => [c.ps[i], c.pc[i] / 100, SC.ddrone[c.ps[i]], SC.dtrain[c.ps[i]]]),
        hovertemplate: `%{x}<br>${t('res.hover.planetMax')} %{y:.2f}<br>${t('res.hover.clear')} %{customdata[1]:.2f}`
          + `<br>${t('res.hover.days', {a: '%{customdata[2]}', b: '%{customdata[3]}'})}`
          + (key === 'no' ? `<br>${t('res.hover.noCoreg')}` : '')
          + '<extra></extra>',
        marker: {color: P, size: 8, symbol, line: {width: 1.5, color: P}}});
    }
  }
  if (c.nLab) {
    const src = (k) => (c.lsrc[k] ? t('res.paulinoUnverified') : 'Vicente');
    const pv = (v) => (v == null || v < 0 ? t('res.na') : (v / 100).toFixed(2));
    const trainNote = (k) => (c.ltr[k] ? `<br>${t('res.hover.trainLabel')}` : '');
    const row = (name, label, ks, marker, text) => traces.push({
      x: ks.map((k) => dd[c.li[k]]), y: ks.map(() => label), name, yaxis: 'y3', mode: 'markers', marker,
      showlegend: false,  // the row names on the axis say what these are
      text: ks.map(text), hovertemplate: '%{x}<br>%{text}<extra></extra>'});
    const all = c.li.map((_, k) => k);
    const answer = (v) => (['no', 'maybe', 'yes'][v] ? t(`lab.code.${['no', 'maybe', 'yes'][v]}`) : t('res.na'));
    const fText = (k) => t('res.hover.labeledFlowering', {v: answer(c.lf[k]), src: src(k)})
      + `<br>${t('res.hover.droneF', {p: pv(c.f && c.f[c.li[k]])})}` + trainNote(k);
    const lText = (k) => t('res.hover.labeledLeaf', {v: c.ll[k], src: src(k)})
      + `<br>${t('res.hover.droneL', {p: pv(c.d && c.d[c.li[k]])})}` + trainNote(k);
    const sym = (ks, base) => ks.map((k) => (c.lsrc[k] ? base.replace('square', 'diamond') : base));
    row('label: not flowering', 'flowering', all.filter((k) => c.lf[k] === 0),
        {color: G, size: 4, symbol: 'square'}, fText);
    let ks = all.filter((k) => c.lf[k] === 1);
    row('label: maybe flowering', 'flowering', ks,
        {color: F, size: 10, symbol: sym(ks, 'square-open'), line: {width: 2}}, fText);
    ks = all.filter((k) => c.lf[k] === 2);
    row('label: flowering', 'flowering', ks, {color: F, size: 10, symbol: sym(ks, 'square')}, fText);
    row('label: in leaf', 'leafless', all.filter((k) => c.ll[k] >= 50),
        {color: G, size: 4, symbol: 'square'}, lText);
    ks = all.filter((k) => c.ll[k] >= 0 && c.ll[k] < 50);
    row('label: leafless (leaf cover < 50%)', 'leafless', ks,
        {color: L, size: 10, symbol: sym(ks, 'square')}, lText);
  }
  const sh = speciesShares(cur.sp);
  const spName = cur.sp === '__all' ? t('res.allSpeciesLower') : cur.sp;
  traces.push({x: dd, y: sh.dn.map(([e, n]) => (n ? e / n : null)), name: t('res.trace.speciesDrone'),
    xaxis: 'x', yaxis: 'y2', legend: 'legend2', mode: 'lines+markers', line: {color: N, width: 2},
    marker: {size: 4}, connectgaps: true, customdata: sh.dn,
    hovertemplate: `%{x}<br>${t('res.hover.speciesDrone', {a: '%{customdata[0]}', b: '%{customdata[1]}'})}<extra></extra>`});
  const sIdx = SC.date.map((_, s) => s).filter((s) => sh.pn[s][1] >= MIN_OBS);
  traces.push({x: sIdx.map((s) => SC.date[s]), y: sIdx.map((s) => sh.pn[s][0] / sh.pn[s][1]),
    name: t('res.trace.speciesPlanet'), xaxis: 'x', yaxis: 'y2', legend: 'legend2', mode: 'markers',
    marker: {size: 6, color: P},
    customdata: sIdx.map((s) => [...sh.pn[s], s]), isPlanet: true, sceneAt: 2,
    hovertemplate: `%{x}<br>${t('res.hover.speciesPlanet', {a: '%{customdata[0]}', b: '%{customdata[1]}'})}<extra></extra>`});

  const grid = COLORS.grid;
  const shapes = [{type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0.5, y1: 0.5,
                   line: {color: COLORS.text2, width: 1, dash: 'dot'}}];
  if (cur.date) {
    for (const yref of (HAS_LABELS ? ['y', 'y3', 'y2'] : ['y', 'y2'])) {
      shapes.push({type: 'line', xref: 'x', x0: cur.date, x1: cur.date,
        yref: `${yref} domain`, y0: 0, y1: 1, line: {color: 'rgba(255,255,255,.75)', width: 1}});
    }
  }
  const prev = ts.layout && ts.layout.xaxis && ts.layout.xaxis.range;
  const axis = {gridcolor: grid, zeroline: false, linecolor: grid, tickfont: {color: COLORS.text2}};
  const layout = {
    margin: {l: 58, r: 12, t: 26, b: 26}, hovermode: 'closest', showlegend: true,
    separators: '.,',   // decimal point in both languages, as in Panama
    legend: {orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: {size: 11}},
    // The species panel's own legend, inside its top-right corner.
    legend2: {orientation: 'h', y: 0.30, yanchor: 'top', x: 1, xanchor: 'right',
              bgcolor: 'rgba(25,25,25,.8)', font: {size: 11}},
    xaxis: {...axis, type: 'date', anchor: 'y2', range: prev},
    yaxis: {...axis, domain: [HAS_LABELS ? 0.57 : 0.42, 1], range: [-0.03, 1.03],
            title: {text: t('res.axis.crown', {tag: c.tag}), font: {size: 11}}},
    yaxis3: {...axis, domain: [0.38, 0.50], anchor: 'x', type: 'category', categoryorder: 'array',
             categoryarray: ['leafless', 'flowering'], range: [-0.6, 1.6], visible: HAS_LABELS,
             tickfont: {size: 10, color: COLORS.text2},
             tickvals: ['leafless', 'flowering'], ticktext: [t('common.leafless'), t('common.flowering')]},
    yaxis2: {...axis, domain: [0, 0.30], rangemode: 'tozero',
             title: {text: t('res.axis.share'), font: {size: 11}}},
    annotations: [...(HAS_LABELS ? [{text: t('res.axis.humanLabels'),
                   xref: 'paper', yref: 'paper', x: 0, y: 0.505, yanchor: 'bottom', showarrow: false, xanchor: 'left',
                   font: {size: 11, color: COLORS.text2}}] : []),
                  {text: t('res.axis.speciesNote', {sp: esc(spName), px: MIN_PX, n: MIN_OBS}),
                   xref: 'paper', yref: 'paper', x: 0, y: 0.31, yanchor: 'bottom', showarrow: false, xanchor: 'left',
                   font: {size: 11, color: COLORS.text2}}],
    shapes, plot_bgcolor: COLORS.surface, paper_bgcolor: COLORS.surface,
    font: {family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: COLORS.text},
    hoverlabel: {bgcolor: '#000', bordercolor: '#363636', font: {color: COLORS.text, size: 11}},
  };
  Plotly.react(ts, traces, layout, {displaylogo: false, responsive: true, locale: I18n.lang,
    modeBarButtonsToRemove: ['select2d', 'lasso2d', 'toImage']});
  if (!ts.dataset.wired) {
    ts.dataset.wired = '1';
    ts.on('plotly_click', (ev) => {
      const p = ev.points[0];
      const sceneI = p.data.isPlanet && p.customdata ? p.customdata[p.data.sceneAt || 0] : null;
      // A click on a Planet point shows that scene; any other shows the flight.
      if (sceneI != null && !isPlanet() && !planetOn()) $('imglayer').value = 'planet';
      if (sceneI == null && series() === 'planet' && !isPlanet()) $('imglayer').value = 'drone';
      setDate(String(p.x), sceneI);
      renderSide(byTag.get(cur.tag));
      drawMap(); drawPlot();
    });
  }
}

/* ------------------------------------------------------------ dialogs */

function showAbout() {
  // The paragraphs are markup (res.aboutText.*); only the run's names are filled in.
  const p = (k, vars) => `<p>${t(`res.aboutText.${k}`, vars)}</p>`;
  Shell.dialog(`
    <h2>${esc(t('res.about'))}</h2>
    ${p('drone', {end: esc(D.phantomEnd)})}
    ${p('planet', {title: esc(D.run.title), dir: esc(D.run.applyDir)})}
    ${p('planetImages')}
    ${p('manual')}
    ${p('images')}
    <p class="muted">${esc(t('res.aboutText.click'))}</p>`);
}
function showHelp() {
  const keys = [['← →', 'step'], ['Z', 'crown'], ['0', 'plot'], ['H', 'hide'], ['D / P', 'layer']];
  Shell.dialog(`<h2>${esc(t('common.keyboardShortcuts'))}</h2><table>${
    keys.map(([k, what]) => `<tr><td><kbd>${k}</kbd></td><td>${esc(t(`res.keys.${what}`))}</td></tr>`).join('')}</table>
    <p class="muted">${esc(t('res.keys.footer'))}</p>`);
}

/* ------------------------------------------------------------- wiring */

function onModeChange() {
  const was = cur.mode;
  cur.mode = $('mode').value;
  setDate(cur.date);
  const c = byTag.get(cur.tag);
  if (isManual() && was !== 'manual' && was !== 'disagree' && c && !c.lmap.has(cur.droneI)) {
    // The crown has no label on this flight: go to its last labeled flight,
    // else the last phantom flight.
    setDate(c.nLab ? D.droneDates[c.li[c.li.length - 1]] : D.phantomEnd);
  }
  drawMap(); drawPlot();
}
function wire() {
  $('prev-date').onclick = () => step(-1);
  $('next-date').onclick = () => step(1);
  $('mode').onchange = onModeChange;
  for (const b of $('imglayer').querySelectorAll('button')) {
    b.onclick = () => { $('imglayer').value = b.dataset.value; onModeChange(); };
  }
  $('lscore').onchange = $('lcloud').onchange = onModeChange;
  $('fillop').oninput = () => vecLayer.changed();
  $('fit-crown').onclick = fitCrown;
  $('fit-native').onclick = fitNative;
  $('fit-plot').onclick = fitPlot;
  $('about-btn').onclick = showAbout;
  $('help-btn').onclick = showHelp;
  $('species').onchange = () => {
    cur.sp = $('species').value; const l = fillCrowns(); selectCrown(l[0].tag);
  };
  $('crown').onchange = () => selectCrown(+$('crown').value);
  $('onlylab').onchange = () => {
    const l = fillCrowns(); selectCrown(l.some((c) => c.tag === cur.tag) ? cur.tag : l[0].tag);
  };
  $('tagq').onchange = (ev) => {
    const t = +ev.target.value.trim();
    ev.target.style.borderColor = byTag.has(t) ? '' : '#dc3c3d';
    if (byTag.has(t)) selectCrown(t);
  };
  $('minclear').onchange = $('showempty').onchange = () => {
    renderSide(byTag.get(cur.tag)); drawMap(); drawPlot();
  };
  $('run').onchange = () => { location.search = `?run=${$('run').value}`; };
  window.addEventListener('resize', () => Plotly.Plots.resize($('ts')));
  Shell.splitter('results', () => { map.updateSize(); Plotly.Plots.resize($('ts')); });
  document.addEventListener('keydown', (ev) => {
    if (ev.target.matches('input[type=text], textarea, select') || ev.metaKey || ev.ctrlKey) return;
    if (Shell.modalKey(ev)) return;
    const k = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
    const show = (layer) => { $('imglayer').value = layer; onModeChange(); };
    const actions = {
      ArrowLeft: () => step(-1), ArrowRight: () => step(1), z: fitCrown, 0: fitPlot,
      h: () => { $('mode').value = cur.mode === 'off' ? 'species' : 'off'; onModeChange(); },
      d: () => show('drone'), p: () => show('planet'),
    };
    if (actions[k]) { ev.preventDefault(); actions[k](); }
  });
}

async function main() {
  if (!await Shell.init('results')) return;
  const runs = await api('/results-data/runs.json');
  const run = new URLSearchParams(location.search).get('run') || runs.default;
  $('run').innerHTML = runs.runs.map((r) =>
    `<option value="${esc(r.id)}"${r.id === run ? ' selected' : ''}>${esc(r.title)}</option>`).join('');
  $('run').hidden = runs.runs.length < 2;
  prepare(await api(`/results-data/${run}/data.json`));
  wire();
  cur.mode = $('mode').value;   // the browser may restore the controls on reload
  buildFeatures();
  const species = fillSpecies();
  const hashTag = +location.hash.slice(1);
  cur.sp = byTag.has(hashTag) ? byTag.get(hashTag).sp : species[0].name;
  $('species').value = cur.sp;
  const first = fillCrowns();
  cur.tag = byTag.has(hashTag) ? hashTag : first[0].tag;
  // Start on the selected crown's last drone event, else the last flight.
  const c = byTag.get(cur.tag);
  const lastEvent = c.e ? c.e.map((v, i) => (v > 50 ? i : -1)).filter((i) => i >= 0).pop() : null;
  setDate(D.droneDates[lastEvent ?? D.droneDates.length - 1]);
  map.updateSize();
  view.fit(vecSource.getExtent(), {padding: [95, 20, 45, 20]});
  selectCrown(cur.tag);
}

main().catch((e) => {
  console.error(e);
  $('crown-card').innerHTML = `<p class="warn">${esc(t('res.loadFailed', {err: e.message}))}</p>`;
});
