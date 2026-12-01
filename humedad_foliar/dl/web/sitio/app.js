"use strict";
// Mapa de humedad foliar de Galicia: lee datos/ (actualizar.py) y lo pinta sobre Leaflet.

const ZONA = "Europe/Madrid";
const RAMPAS = {
  ylgnbu: ["#ffffd9", "#edf8b1", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#253494", "#081d58"],
  purples: ["#fcfbfd", "#efedf5", "#dadaeb", "#bcbddc", "#9e9ac8", "#807dba", "#6a51a3", "#54278f", "#3f007d"],
  blues: ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"],
  ylorrd: ["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#bd0026", "#800026"],
};
// Cada capa: rampa, rango de valores, unidades, título de la leyenda y si es diaria
const CAPAS = {
  p: { rampa: "ylgnbu", min: 0, max: 100, ud: "%", titulo: "Probabilidad de hoja mojada (%)", marcas: [0, 25, 50, 75, 100] },
  lwd: { rampa: "ylgnbu", min: 0, max: 24, ud: "h", titulo: "Horas mojadas del día", marcas: [0, 6, 12, 18, 24], diaria: true },
  dis: { rampa: "purples", min: 0, max: 8, ud: "h", titulo: "Diferencia entre entrenamientos (h del día)", marcas: [0, 2, 4, 6, "8+"], diaria: true },
  hr: { rampa: "blues", min: 40, max: 100, ud: "%", titulo: "Humedad relativa (%), AROME o HARMONIE", marcas: [40, 55, 70, 85, 100] },
  t: { rampa: "ylorrd", min: -5, max: 30, ud: "°C", titulo: "Temperatura (°C), AROME o HARMONIE", marcas: [-5, 5, 15, 25, 30] },
};

const $ = (id) => document.getElementById(id);
const st = { capa: "p", h: 0, punto: null, play: null, opacidad: 0.75 };
let meta, N, H, masc, idxRejilla, pixLienzo, fila, D = {}, dias, diaDeHora, cache = {};

// ------------------------------------------------------------------ utilidades

function hex2rgb(h) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }

function lut(nombre) {  // 256 colores interpolados de la rampa
  const c = RAMPAS[nombre].map(hex2rgb), out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (c.length - 1), k = Math.min(c.length - 2, Math.floor(x)), f = x - k;
    for (let j = 0; j < 3; j++) out[i * 3 + j] = c[k][j] + (c[k + 1][j] - c[k][j]) * f;
  }
  return out;
}
const LUTS = Object.fromEntries(Object.keys(RAMPAS).map((k) => [k, lut(k)]));

async function binario(nombre) {
  const r = await fetch(`datos/${nombre}.bin.gz?v=${encodeURIComponent(meta.generado)}`);
  if (!r.ok) throw new Error(`${nombre}: HTTP ${r.status}`);
  const b = new Uint8Array(await r.arrayBuffer());
  if (b[0] !== 0x1f || b[1] !== 0x8b) return b;  // el servidor ya lo descomprimió
  const s = new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

const fmtDia = new Intl.DateTimeFormat("es-ES", { timeZone: ZONA, weekday: "short", day: "numeric", month: "short" });
const fmtCorto = new Intl.DateTimeFormat("es-ES", { timeZone: ZONA, weekday: "short", day: "numeric" });
const fmtNum = new Intl.DateTimeFormat("es-ES", { timeZone: ZONA, day: "numeric" });
const fmtHora = new Intl.DateTimeFormat("es-ES", { timeZone: ZONA, hour: "2-digit", minute: "2-digit" });
const fmtClave = new Intl.DateTimeFormat("en-CA", { timeZone: ZONA, year: "numeric", month: "2-digit", day: "2-digit" });
const fecha = (h) => new Date(Date.parse(meta.hora0) + h * 3600e3);

function color(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }

// ------------------------------------------------------------------ valores

function diaria(nombre, d) {  // horas mojadas (lwd) o diferencia entre semillas (dis) del día d, por píxel
  const clave = nombre + d;
  if (cache[clave]) return cache[clave];
  const { h0, h1 } = dias[d], out = new Uint8Array(N);
  if (nombre === "lwd") {
    for (let h = h0; h < h1; h++) {
      const o = h * N;
      for (let k = 0; k < N; k++) if (D.p[o + k] !== 255 && D.p[o + k] >= 50) out[k]++;
    }
  } else {
    const n = new Uint8Array(N * meta.semillas);
    for (let h = h0; h < h1; h++) {
      const o = h * N;
      for (let k = 0; k < N; k++) for (let s = 0; s < meta.semillas; s++) if (D.s[o + k] & (1 << s)) n[k * meta.semillas + s]++;
    }
    for (let k = 0; k < N; k++) {
      let mn = 99, mx = 0;
      for (let s = 0; s < meta.semillas; s++) { const v = n[k * meta.semillas + s]; mn = Math.min(mn, v); mx = Math.max(mx, v); }
      out[k] = mx - mn;
    }
  }
  return (cache[clave] = out);
}

function valor(capa, k, h) {  // valor físico del píxel k a la hora h, o null
  if (capa === "lwd" || capa === "dis") return diaria(capa, diaDeHora[h])[k];
  const v = D[capa][h * N + k];
  if (v === 255) return null;
  return capa === "t" ? v / 4 - 30 : v;
}

// ------------------------------------------------------------------ mapa

const MOVIL = matchMedia("(max-width: 640px)").matches;
const mapa = L.map("mapa", { zoomControl: false, minZoom: 6, maxZoom: 18 });
mapa.fitBounds([[41.8, -9.3], [43.8, -6.7]], { paddingTopLeft: [MOVIL ? 0 : 300, 0] });
L.control.zoom({ position: MOVIL ? "bottomright" : "topright" }).addTo(mapa);
L.control.scale({ imperial: false, position: "bottomright" }).addTo(mapa);
const FONDOS = {
  osm: L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>' }),
  pnoa: L.tileLayer("https://www.ign.es/wmts/pnoa-ma?service=WMTS&request=GetTile&version=1.0.0&format=image/jpeg" +
    "&layer=OI.OrthoimageCoverage&style=default&tilematrixset=GoogleMapsCompatible&tilematrix={z}&tilerow={y}&tilecol={x}", {
    maxZoom: 19, attribution: 'PNOA cedido por © <a href="https://www.ign.es">IGN</a>' }),
};
let fondo = FONDOS.osm.addTo(mapa);
mapa.attributionControl.addAttribution('Datos: <a href="https://open-meteo.com/">Open-Meteo</a> (ECMWF, Météo-France, DMI)');

let capaImg = null, marcador = null;
const lienzo = document.createElement("canvas");

function preparar() {  // del lienzo (Mercator) a las celdas de la rejilla (lat/lon regular)
  const { filas, columnas, la0, lo0, paso } = meta;
  const sur = la0 - paso / 2, norte = la0 + (filas - 0.5) * paso;
  const merc = (la) => Math.log(Math.tan(Math.PI / 4 + (la * Math.PI) / 360));
  const yS = merc(sur), yN = merc(norte), alto = filas * 4;
  lienzo.width = columnas; lienzo.height = alto;
  fila = new Int32Array(alto);
  for (let r = 0; r < alto; r++) {
    const y = yN - ((r + 0.5) / alto) * (yN - yS);
    const la = ((2 * Math.atan(Math.exp(y)) - Math.PI / 2) * 180) / Math.PI;
    fila[r] = Math.min(filas - 1, Math.max(0, Math.floor((la - sur) / paso)));
  }
  idxRejilla = new Int32Array(filas * columnas).fill(-1);
  let k = 0;
  for (let c = 0; c < filas * columnas; c++) if (masc[c]) idxRejilla[c] = k++;  // mismo orden que la rejilla
  pixLienzo = new Int32Array(alto * columnas);
  for (let r = 0; r < alto; r++) for (let j = 0; j < columnas; j++) pixLienzo[r * columnas + j] = idxRejilla[fila[r] * columnas + j];
  const limites = [[sur, lo0 - paso / 2], [norte, lo0 + (columnas - 0.5) * paso]];
  capaImg = L.imageOverlay(lienzo.toDataURL(), limites, { opacity: st.opacidad, className: "pixelado" }).addTo(mapa);
}

function pintar() {
  const c = CAPAS[st.capa], tabla = LUTS[c.rampa], ctx = lienzo.getContext("2d");
  const img = ctx.createImageData(lienzo.width, lienzo.height), px = img.data;
  const vals = new Float32Array(N).fill(NaN);
  for (let k = 0; k < N; k++) { const v = valor(st.capa, k, st.h); if (v !== null) vals[k] = v; }
  for (let q = 0; q < pixLienzo.length; q++) {
    const k = pixLienzo[q];
    if (k < 0 || Number.isNaN(vals[k])) continue;
    const i = Math.round(Math.min(1, Math.max(0, (vals[k] - c.min) / (c.max - c.min))) * 255) * 3;
    px[q * 4] = tabla[i]; px[q * 4 + 1] = tabla[i + 1]; px[q * 4 + 2] = tabla[i + 2]; px[q * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  capaImg.setUrl(lienzo.toDataURL());
  const f = fecha(st.h);
  const d = dias[diaDeHora[st.h]];
  $("fecha").innerHTML = c.diaria
    ? `<b>${fmtDia.format(f)}</b>${d.h1 - d.h0 < 24 ? `día incompleto (${d.h1 - d.h0} h)` : "día completo"}`
    : `<b>${fmtHora.format(f)}</b>${fmtDia.format(f)}`;
  $("hora").value = st.h;
  if (st.punto) grafica();
}

function leyenda() {
  const c = CAPAS[st.capa];
  $("leyenda").innerHTML = `<div class="titulo">${c.titulo}</div>
    <div class="barra" style="background:linear-gradient(to right,${RAMPAS[c.rampa].join(",")})"></div>
    <div class="marcas">${c.marcas.map((m) => `<span>${m}</span>`).join("")}</div>`;
}

// ------------------------------------------------------------------ línea de tiempo

function tira() {  // media regional de la probabilidad en cada hora
  const t = $("tira"), r = devicePixelRatio || 1;
  t.width = t.clientWidth * r; t.height = t.clientHeight * r;
  const ctx = t.getContext("2d"), tabla = LUTS.ylgnbu, w = t.width / H;
  for (let h = 0; h < H; h++) {
    let s = 0, n = 0;
    for (let k = 0; k < N; k++) { const v = D.p[h * N + k]; if (v !== 255) { s += v; n++; } }
    const i = Math.round((n ? s / n / 100 : 0) * 255) * 3;
    ctx.fillStyle = `rgb(${tabla[i]},${tabla[i + 1]},${tabla[i + 2]})`;
    ctx.fillRect(Math.floor(h * w), 0, Math.ceil(w), t.height);
  }
  const f = $("linea").clientWidth / dias.length < 70 ? fmtNum : fmtCorto;
  $("dias").innerHTML = dias.map((d) => {
    const x0 = (d.h0 / H) * 100, xm = (((d.h0 + d.h1) / 2) / H) * 100;
    return `${d.h0 ? `<i style="left:${x0}%"></i>` : ""}${d.h1 - d.h0 >= 8 ? `<span style="left:${xm}%">${f.format(fecha(d.h0))}</span>` : ""}`;
  }).join("");
}

function alternarPlay(forzarParada) {
  if (st.play || forzarParada) {
    clearInterval(st.play); st.play = null;
    $("play").textContent = "▶"; $("play").setAttribute("aria-label", "Reproducir");
    return;
  }
  if (CAPAS[st.capa].diaria) return;
  $("play").textContent = "❚❚"; $("play").setAttribute("aria-label", "Pausar");
  st.play = setInterval(() => { st.h = (st.h + 1) % H; pintar(); }, 250);
}

// ------------------------------------------------------------------ punto

function abrirPunto(latlng, nombre) {
  const { la0, lo0, paso, columnas, filas } = meta;
  const i = Math.round((latlng.lat - la0) / paso), j = Math.round((latlng.lng - lo0) / paso);
  const k = i >= 0 && i < filas && j >= 0 && j < columnas ? idxRejilla[i * columnas + j] : -1;
  if (marcador) marcador.remove();
  if (k < 0) {
    marcador = L.popup().setLatLng(latlng).setContent("Fuera de Galicia: sin datos").openOn(mapa);
    return;
  }
  marcador = L.circleMarker(latlng, { radius: 6, color: "#111", weight: 2, fillColor: "#fff", fillOpacity: 1 }).addTo(mapa);
  st.punto = { k, latlng };
  $("punto-titulo").textContent = nombre || `${latlng.lat.toFixed(3)}° N, ${Math.abs(latlng.lng).toFixed(3)}° O`;
  $("punto").hidden = false;
  grafica();
  const dd = dias.map((d, n) => {
    const cs = Array(meta.semillas).fill(0);
    for (let h = d.h0; h < d.h1; h++) for (let s = 0; s < meta.semillas; s++) if (D.s[h * N + k] & (1 << s)) cs[s]++;
    const mn = Math.min(...cs), mx = Math.max(...cs), inc = d.h1 - d.h0 < 24 ? ` (${d.h1 - d.h0} h)` : "";
    return `<div title="Horas mojadas del día${inc}; entre paréntesis, lo que dan los entrenamientos">` +
      `${(MOVIL ? fmtNum : fmtCorto).format(fecha(d.h0))}<b>${diaria("lwd", n)[k]} h</b>${mx > mn ? `${mn}–${mx}` : "&nbsp;"}</div>`;
  });
  $("punto-dias").innerHTML = dd.join("");
}

function grafica() {
  const cv = $("grafica"), r = devicePixelRatio || 1, k = st.punto.k;
  cv.width = cv.clientWidth * r; cv.height = cv.clientHeight * r;
  const ctx = cv.getContext("2d"), W = cv.clientWidth, Hc = cv.clientHeight;
  ctx.scale(r, r);
  const iz = 30, de = 6, ar = 6, ab = 16, x = (h) => iz + (h / H) * (W - iz - de), y = (p) => ar + (1 - p / 100) * (Hc - ar - ab);
  const tinta2 = color("--tinta2"), borde = color("--borde"), acento = "#1d91c0";
  ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = tinta2; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const p of [0, 50, 100]) {
    ctx.strokeStyle = borde; ctx.lineWidth = 1; ctx.setLineDash(p === 50 ? [3, 3] : []);
    ctx.beginPath(); ctx.moveTo(iz, y(p)); ctx.lineTo(W - de, y(p)); ctx.stroke();
    ctx.fillText(`${p}%`, iz - 4, y(p));
  }
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(29,145,192,0.16)";  // horas que cuentan como mojadas
  for (let h = 0; h < H; h++) {
    const moj = (q) => q < H && D.p[q * N + k] !== 255 && D.p[q * N + k] >= 50;
    if (!moj(h)) continue;
    let h2 = h; while (moj(h2 + 1)) h2++;
    ctx.fillRect(x(h), ar, x(h2 + 1) - x(h), Hc - ar - ab); h = h2;
  }
  ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  for (const d of dias) {
    if (d.h0) { ctx.strokeStyle = borde; ctx.beginPath(); ctx.moveTo(x(d.h0), ar); ctx.lineTo(x(d.h0), Hc - ab); ctx.stroke(); }
    if (d.h1 - d.h0 >= 8) { ctx.fillStyle = tinta2; ctx.fillText(((W - iz) / dias.length < 70 ? fmtNum : fmtCorto).format(fecha(d.h0)), x((d.h0 + d.h1) / 2), Hc - 3); }
  }
  ctx.strokeStyle = acento; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
  let dentro = false;
  for (let h = 0; h < H; h++) {
    const v = D.p[h * N + k];
    if (v === 255) { dentro = false; continue; }
    const px = x(h + 0.5), py = y(v);
    if (dentro) ctx.lineTo(px, py); else ctx.moveTo(px, py);
    dentro = true;
  }
  ctx.stroke();
  ctx.strokeStyle = color("--tinta"); ctx.lineWidth = 1.5;  // hora elegida
  ctx.beginPath(); ctx.moveTo(x(st.h + 0.5), ar); ctx.lineTo(x(st.h + 0.5), Hc - ab); ctx.stroke();
  cv.onmousemove = (e) => {
    const h = Math.floor(((e.offsetX - iz) / (W - iz - de)) * H);
    if (h < 0 || h >= H) { $("tip").hidden = true; return; }
    const v = D.p[h * N + k], partes = [`${fmtDia.format(fecha(h))} ${fmtHora.format(fecha(h))}`,
      v === 255 ? "sin dato" : `${v}% ${v >= 50 ? "(mojada)" : "(seca)"}`];
    if (D.hr) { const hr = valor("hr", k, h); if (hr !== null) partes.push(`HR ${hr}%`); }
    if (D.t) { const t = valor("t", k, h); if (t !== null) partes.push(`${t.toFixed(1)} °C`); }
    const tip = $("tip"); tip.textContent = partes.join(" · "); tip.hidden = false;
    tip.style.left = `${Math.min(e.offsetX + 10, W - tip.offsetWidth)}px`; tip.style.top = "0px";
  };
  cv.onmouseleave = () => { $("tip").hidden = true; };
  cv.onclick = (e) => {
    const h = Math.floor(((e.offsetX - iz) / (W - iz - de)) * H);
    if (h >= 0 && h < H) { alternarPlay(true); st.h = h; pintar(); }
  };
}

// ------------------------------------------------------------------ controles

async function elegirCapa(capa) {
  if ((capa === "hr" || capa === "t") && !D[capa]) {
    $("estado").hidden = false; $("estado").textContent = "Cargando capa…";
    D[capa] = await binario(capa);
    $("estado").hidden = true;
  }
  st.capa = capa;
  if (CAPAS[capa].diaria) alternarPlay(true);
  leyenda(); pintar();
}

function controles() {
  document.querySelectorAll("input[name=capa]").forEach((e) => e.addEventListener("change", () => elegirCapa(e.value)));
  document.querySelectorAll("input[name=fondo]").forEach((e) => e.addEventListener("change", () => {
    fondo.remove(); fondo = FONDOS[e.value].addTo(mapa); fondo.bringToBack();
  }));
  $("opacidad").addEventListener("input", (e) => { st.opacidad = +e.target.value; capaImg.setOpacity(st.opacidad); });
  $("suave").addEventListener("change", (e) => capaImg.getElement().classList.toggle("pixelado", !e.target.checked));
  $("hora").addEventListener("input", (e) => { alternarPlay(true); st.h = +e.target.value; pintar(); });
  $("play").addEventListener("click", () => alternarPlay());
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.target.type !== "range") return;
    if (e.code === "Space") { e.preventDefault(); alternarPlay(); }
  });
  $("plegar").addEventListener("click", () => {
    const p = $("panel").classList.toggle("plegado");
    $("plegar").textContent = p ? "+" : "–"; $("plegar").setAttribute("aria-expanded", String(!p));
  });
  $("abrir-acerca").addEventListener("click", () => $("acerca").showModal());
  $("cerrar-punto").addEventListener("click", () => { $("punto").hidden = true; st.punto = null; if (marcador) marcador.remove(); });
  mapa.on("click", (e) => abrirPunto(e.latlng));
  $("buscar").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("lugar").value.trim();
    if (!q) return;
    const url = "https://nominatim.openstreetmap.org/search?format=json&limit=1&countrycodes=es&bounded=1" +
      `&viewbox=-9.4,43.9,-6.6,41.7&q=${encodeURIComponent(q)}`;
    try {
      const r = await (await fetch(url, { headers: { "Accept-Language": "es" } })).json();
      if (!r.length) { $("lugar").setCustomValidity("No encontrado en Galicia"); $("lugar").reportValidity(); return; }
      $("lugar").setCustomValidity("");
      const ll = L.latLng(+r[0].lat, +r[0].lon);
      mapa.setView(ll, 13);
      abrirPunto(ll, r[0].display_name.split(",").slice(0, 2).join(","));
    } catch { /* sin conexión con el buscador */ }
  });
  $("lugar").addEventListener("input", () => $("lugar").setCustomValidity(""));
  addEventListener("resize", () => { tira(); if (st.punto) grafica(); });
}

// ------------------------------------------------------------------ inicio

async function inicio() {
  try {
    meta = await (await fetch("datos/meta.json", { cache: "no-cache" })).json();
    N = meta.pixeles; H = meta.horas;
    [D.p, D.s, masc] = await Promise.all([binario("p"), binario("s"), binario("mascara")]);
  } catch (e) {
    $("estado").textContent = "No se pudieron cargar los datos. Prueba a recargar la página.";
    throw e;
  }
  diaDeHora = new Int32Array(H); dias = [];
  for (let h = 0; h < H; h++) {
    const clave = fmtClave.format(fecha(h));
    if (!dias.length || dias[dias.length - 1].clave !== clave) dias.push({ clave, h0: h, h1: h });
    dias[dias.length - 1].h1 = h + 1;
    diaDeHora[h] = dias.length - 1;
  }
  $("hora").max = H - 1;
  st.h = H - 1;
  const gen = new Date(Date.parse(meta.generado.replace("Z", ":00Z")));
  $("generado").textContent = `Datos actualizados: ${fmtDia.format(gen)} ${fmtHora.format(gen)} (hora peninsular).`;
  preparar(); controles(); leyenda(); tira(); pintar();
  if (MOVIL) $("plegar").click();
  $("estado").hidden = true;
}
inicio();
