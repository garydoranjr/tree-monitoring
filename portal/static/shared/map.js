/* Shared map pieces: the plot's projection, the drone mosaics as
 * cloud-optimized GeoTIFFs read with HTTP range requests, outline styles and
 * the scale readout. Needs OpenLayers (ol) loaded first.
 */
'use strict';

const CrownMap = (() => {
  const proj = new ol.proj.Projection({code: 'EPSG:32617', units: 'm'});
  ol.proj.addProjection(proj);

  // Image sources of the last few flights are kept, so stepping back and
  // forth between neighboring flights does not reload tiles. Evicted sources
  // are left to the garbage collector: disposing a source the layer has just
  // released left the map black.
  const sources = new Map();
  const MAX_SOURCES = 5;
  function droneSource(date) {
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

  const styleCache = new Map();
  function cachedStyle(color, width, fill = 'rgba(0,0,0,0)') {
    const key = `${color}|${width}|${fill}`;
    if (!styleCache.has(key)) {
      styleCache.set(key, new ol.style.Style({
        stroke: new ol.style.Stroke({color, width}),
        fill: new ol.style.Fill({color: fill})}));
    }
    return styleCache.get(key);
  }
  const selectedStyle = [
    new ol.style.Style({stroke: new ol.style.Stroke({color: 'rgba(0,0,0,.75)', width: 5})}),
    new ol.style.Style({stroke: new ol.style.Stroke({color: '#ffffff', width: 2.5}),
                        fill: new ol.style.Fill({color: 'rgba(0,0,0,0)'})}),
  ];

  function makeView() {
    return new ol.View({
      projection: proj, center: [626000, 1012000], resolution: 0.6,
      minResolution: 0.004, maxResolution: 3, constrainResolution: false});
  }

  /* "8.8 cm per screen pixel · 27% of full resolution" */
  function scaleText(res, nativeRes) {
    if (!res) return '';
    const cm = res * 100;
    let text = `${cm < 10 ? cm.toFixed(1) : cm.toFixed(0)} cm per screen pixel`;
    if (nativeRes) {
      const k = nativeRes / (res * (window.devicePixelRatio || 1));
      text += k >= 0.995 ? ` · full resolution${k > 1.05 ? ` ×${k.toFixed(1)}` : ''}`
                         : ` · ${(k * 100).toFixed(0)}% of full resolution`;
    }
    return text;
  }

  /* The smallest feature under a pixel, so a crown inside another can be picked. */
  function smallestAt(map, pixel, layer) {
    let best = null, bestArea = Infinity;
    map.forEachFeatureAtPixel(pixel, (f) => {
      const a = f.getGeometry().getArea();
      if (a < bestArea) { best = f; bestArea = a; }
    }, {layerFilter: (l) => l === layer});
    return best;
  }

  return {proj, droneSource, cachedStyle, selectedStyle, makeView, scaleText, smallestAt};
})();
