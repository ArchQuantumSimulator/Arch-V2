const $ = id => document.getElementById(id);
function escapeHTML(s) {
  return String(s).replaceAll("&", "&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
}
const paths = {
  circuit:"M3 6h5m6 0h7M3 18h10m4 0h4M8 3h6v6H8zM15 6v8m0 8a4 4 0 1 1 .001 0M15 14v8M11 18h8",
  layers:"m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  history:"M3 4v5h5M3.5 9a9 9 0 1 1 .4 7M12 7v5l3 2",
  sun:"M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  moon:"M20 14A9 9 0 0 1 10 3a9 9 0 1 0 10 11Z",
  help:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 2.8q-1 .4-1 2.2m0 3v.1",
  down:"m6 9 6 6 6-6", arrow:"M4 12h16m-6-6 6 6-6 6",
  settings:"M3 7h9m5 0h4M3 17h4m5 0h9M17 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M12 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0",
  play:"M6 4.5Q6 3 7.5 4L20 11.2q1 .8 0 1.6L7.5 20Q6 21 6 19.5Z",
  stop:"M5 5h14v14H5Z",
  code:"m7 6-6 6 6 6M17 6l6 6-6 6M14 3l-4 18",
  plus:"M5 12h14M12 5v14", minus:"M5 12h14", close:"m6 6 12 12M6 18 18 6",
  folder:"M3 18V6q0-2 2-2h5l2 3h7q2 0 2 2v2M3 19l3-8h16l-3 9H4Z",
  download:"M12 3v12m-5-5 5 5 5-5M4 15v4q0 1 1 1h14q1 0 1-1v-4",
  upload:"M12 15V3m-5 5 5-5 5 5M4 15v4q0 1 1 1h14q1 0 1-1v-4",
  expand:"M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5",
  bars:"M4 20V10m5 10V4m6 16v-7m5 7V7", table:"M3 5h18v14H3ZM3 10h18m-18 5h18M10 5v14",
  globe:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M3 11c1-4 17-4 18 0s-17 5-18 0m4 9c-4-3 4-20 10-16s-5 20-10 16Z",
  chip:"M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  check:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M8 12l3 3 5-6",
  clock:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2",
  trash:"M3 6h18m-12 0V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
};
function icon(name) {
  const fill = ["play", "stop"].includes(name) ? "currentColor" : "none";
  return `<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24" fill="${fill}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
}
document.querySelectorAll("[data-icon]").forEach(el => {
  el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon));
  if (el.classList.contains("icon")) el.setAttribute("aria-label", el.title);
});

function highlight(source) {
  const pattern = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/)|("[^"\n]*")|\b(OPENQASM|include|qreg|creg|measure|barrier|gate|qubit|bit|let|const|uint|int|angle|float|for|in|ctrl|negctrl|inv|pow|reset|if|else)\b|(\b[A-Za-z_]\w*)|(\d+\.?\d*)|([^])/g;
  let html = "";
  for (const [str, comment, string, keyword, name, num] of source.matchAll(pattern)) {
    const type = comment ? "comment" : string ? "string" : keyword ? "keyword" :
      name && QASM.specs.has(name.toUpperCase()) ? "op" : num || name === "pi" ? "num" : "";
    const text = escapeHTML(str);
    html += type ? `<span class="${type}">${text}</span>` : text;
  }
  $("code").innerHTML = html + "\n";
  $("lines").textContent = source.split("\n").map((_, i) => i+1).join("\n");
}
function angleLabel(x) {
  const y = x/Math.PI;
  if (Math.abs(y) < 1e-10) return "0";
  for (const d of [1,2,3,4,5,6,8,10,12,16,32]) {
    const k = Math.round(y*d);
    if (Math.abs(y*d-k) < 1e-8) return (k < 0 ? "−" : "") + (Math.abs(k) === 1 ? "" : Math.abs(k)) + "π" + (d > 1 ? "/" + d : "");
  }
  return String(+x.toFixed(2));
}

function drawCircuit(program, zoom) {
  const el = $("diagram");
  if (!program) {
    el.textContent = "Fix the source to preview the circuit.";
    return;
  }
  const {labels, ops, depth, n} = program;
  const left = 65 + 8 * labels.reduce((max,s) => Math.max(max,s.length),0), right = 68;
  const gap = Math.max(76, Math.min(162, (el.clientWidth-left-right)/(depth+1)));
  const height = Math.max(50, Math.min(94, (el.clientHeight-16)/n));
  const w = Math.max(left + right + gap*(depth+1), el.clientWidth);
  const h = Math.max(n*height+12, el.clientHeight);
  const y = i => h/2 + (i - (n-1)/2) * height;
  const x = layer => left + layer * (w-left-right)/(depth+1);
  let svg = `<svg viewBox="0 0 ${w} ${h}" width="${w*zoom}" height="${h*zoom}" xmlns="http://www.w3.org/2000/svg">`;
  for (let i = 0; i < n; i++) {
    svg += `<g transform="translate(0,${y(i)})">
      <text x="23" y="5" class="wire">${labels[i]}</text><text x="${left-27}" y="5" class="ket">|0⟩</text>
      <path class="rail" d="M${left+3} 0H${w-25}"/>
      <g transform="translate(${w-right+9},0)" class="meter">
        <rect x="-17" y="-17" width="34" height="34" rx="7"/>
        <path d="M-10 5a10 10 0 0 1 20 0M0 5 6-7"/><circle cy="5" r="1.7"/>
      </g></g>`;
  }
  function box(index, name, params) {
    const label = name.startsWith("R") && name.length === 2 ? name[0]+name[1].toLowerCase() : name;
    const arg = params.length === 1 ? angleLabel(params[0]) : "";
    const width = Math.max(38, name.length*10+12, arg.length*7 + 12);
    return `<g transform="translate(0,${y(index)})"><rect x="${-width/2}" y="-19" width="${width}" height="38" rx="7"/>
      <text y="${arg ? -1 : 5}">${label}</text>${arg ? `<text class="angle" y="13">${arg}</text>` : ""}</g>`;
  }
  for (const [i, op] of ops.entries()) {
    const {qs, name, params, layer} = op;
    const color = name.startsWith("C") ? "blue" : name === "RX" ? "pink" :
      name === "RY" ? "mint" : name === "RZ" ? "gold" : "violet";
    const title = `${name}${params.length ? "("+params.join(", ")+")" : ""}  ${qs.map(j => labels[j]).join(", ")} · Line ${op.line}`;
    svg += `<g transform="translate(${x(layer)},0)" data-index="${i}" class="gate ${color}" tabindex="0" role="button" aria-label="${title}"><title>${title}</title>`;
    if (qs.length > 1) svg += `<path d="M0 ${y(Math.min(...qs))}V${y(Math.max(...qs))}"/>`;
    for (const [k, q] of qs.entries()) {
      if (name.endsWith("SWAP") && k >= qs.length-2) {
        svg += `<path transform="translate(0,${y(q)})" d="M-9 -9 9 9M-9 9 9 -9"/>`;
        if (name === "ISWAP") svg += `<text x="14" y="${y(q)-6}">i</text>`;
      } else if (name.startsWith("C") && k < qs.length-1) {
        svg += `<circle cy="${y(q)}" r="6"/>`;
      } else if (["CX","CCX"].includes(name)) {
        svg += `<g transform="translate(0,${y(q)})"><circle class="target" r="15"/><path d="M-15 0H15M0 -15V15"/></g>`;
      } else {
        svg += box(q, name.startsWith("C") ? name.slice(1) : name, params);
      }
    }
    svg += "</g>";
  }
  el.innerHTML = svg + "</svg>";
}

function drawChart(result, offset = 0) {
  const classical = $("metric").value === "classical";
  const data = classical ? result.measurements : result.rows;
  const metric = classical ? "count" : $("metric").value, el = $("chart");
  // Keep even 2^-2048 visible without converting it to a zero double.
  const logValue = row => metric === "amp" ? row.logP/2 : row.logP;
  const peakLog = metric === "count" ? 0 : data.reduce((max,row) => Math.max(max,logValue(row)), -Infinity);
  const exponent = peakLog < -8 ? Math.floor(peakLog / Math.LN10) : 0;
  const value = row => metric === "count" ? row.count : Math.exp(logValue(row) - exponent*Math.LN10);
  const suffix = metric === "p" && !exponent ? "%" : "";
  const fmt = (n, digits) => n > 0 && n < 1e-4 ? n.toExponential(1) : suffix ? (100*n).toFixed(digits)+"%" :
    metric === "count" ? Math.round(n).toLocaleString("en-US") : n.toFixed(digits+1);
  const pageSize = Math.max(1,Math.floor((el.clientWidth-48)/(exponent ? 62 : el.clientWidth < 430 ? 40 : 52)));
  // Keep the rank stable across chart sizes and measurement metrics.
  const rows = data.slice(offset,offset+pageSize);
  $("chartPages").hidden = data.length <= pageSize;
  $("chartPage").textContent = (offset+1)+"–"+(offset+rows.length)+" / "+data.length;
  $("earlierBars").disabled = !offset;
  $("laterBars").disabled = offset+pageSize >= data.length;
  $("earlierBars").onclick = () => drawChart(result,offset-pageSize);
  $("laterBars").onclick = () => drawChart(result,offset+pageSize);
  const peak = data.reduce((v,row) => Math.max(v,value(row)),0) || 1;
  const unit = Math.max(Number.MIN_VALUE,10**Math.floor(Math.log10(peak/4)));
  const tick = [1,1.25,1.5,2,2.5,3,4,5,6,7.5,8,10].find(n => n*unit*4 >= peak*(1-1e-14)) * unit;
  const max = (metric === "count" ? Math.ceil(tick) : tick) * 4;

  const grid = Array.from({length:5}, (_,i) => `<div class="gridline" style="bottom:${i*25}%"><span>${fmt(i*max/4, suffix && max < .1 ? 1 : 0)}</span></div>`).join("");
  const bars = rows.map((row,index) => {
    const prediction = metric === "count" ? "" : (metric === "amp" ? "Magnitude " : "Probability ") + decimalPrediction(logValue(row));
    const probability = metric === "count" ? "Frequency " + (row.count/result.shots*100).toFixed(3)+"%" :
      prediction+" · ln P = "+row.logP;
    const v = value(row), title = `|${row.bits}⟩   ${probability}   ·   ${row.count.toLocaleString("en-US")} shots`;
    return `<button class="bar" data-bits="${row.bits}" title="${title}" aria-label="${title}">
      <span class="bar-fill" style="height:${100*v/max}%"><span>${exponent ? v.toPrecision(6) : fmt(v,1)}</span></span>
      <span class="label">${row.bits.length <= 6 ? row.bits : "#"+(offset+index+1)}</span></button>`;
  }).join("");
  el.innerHTML = `<div class="plot">${grid}${bars}</div>`;
  const low = exponent ? data.reduce((min,r) => Math.min(min,value(r)),Infinity) : 0;
  const total = classical ? result.measurementOutcomes : result.outcomes;
  const other = classical ? result.shots-data.reduce((sum,row) => sum+row.count,0) : result.otherShots;
  const range = exponent ? ` · Scale 10^${exponent}` : "";
  $("legend").textContent = (other ? `Top ${data.length} of ${number(total)}` :
    metric === "count" ? `${number(result.shots)} ${result.shots === 1 ? "shot" : "shots"}` : "Observed states") + range;
  $("legend").title = (classical ? "By shot count" : "By predicted probability") +
    ` · ${number(other)} shots outside the chart` +
    (exponent ? ` · ${low.toPrecision(4)}–${peak.toPrecision(4)} × 10^${exponent}` : "");
}

// Orthographic projection of a rotatable Bloch sphere. The vector has length
// |r|, including for mixed states, and can lie strictly inside the sphere.
let azimuth = .55, tilt = -.36;
function drawSphere(result) {
  const axis = result.bloch[Number($("wire").value) || 0];
  const co = Math.cos(azimuth), si = Math.sin(azimuth), ct = Math.cos(tilt), st = Math.sin(tilt);
  const project = ([x,y,z]) => [100*(x*co - y*si), 100*((x*si+y*co)*st - z*ct), (x*si+y*co)*ct+z*st];
  let back = "", front = "";
  function curve(fn) {
    let last;
    for (let i = 0; i <= 96; i++) {
      const [x,y,z] = project(fn(i*Math.PI/48));
      const pair = x.toFixed(2)+" "+y.toFixed(2);
      if (last) {
        if (z > 0) front += "M"+last+"L"+pair;
        else back += "M"+last+"L"+pair;
      }
      last = pair;
    }
  }
  for (let i = -5; i <= 5; i++) {
    const a = i*Math.PI/12, r = Math.cos(a);
    curve(t => [r*Math.cos(t),r*Math.sin(t),Math.sin(a)]);
  }
  for (let i = 0; i < 10; i++) {
    const a = i*Math.PI/10;
    curve(t => [Math.cos(t)*Math.cos(a),Math.cos(t)*Math.sin(a),Math.sin(t)]);
  }
  const [vx,vy] = project(axis);
  const [fx,fy] = project([axis[0],axis[1],0]);
  let svg = `<svg viewBox="-152 -132 304 264" role="img" aria-label="Bloch vector">
    <defs><radialGradient id="orb" cx=".36" cy=".28" r=".76">
      <stop stop-color="var(--orb-light)"/><stop offset=".85" stop-color="var(--orb-dark)"/>
      <stop offset="1" stop-color="var(--orb-edge)"/></radialGradient></defs>
    <circle r="100" fill="url(#orb)" stroke="var(--mesh)" stroke-width="1.5"/>
    <g fill="none" stroke="var(--mesh)"><path d="${back}" opacity=".25"/><path d="${front}" opacity=".7"/></g>`;
  [[1,0,0],[0,1,0],[0,0,1]].forEach((v,i) => {
    const [x,y] = project(v), name = "XYZ"[i];
    const labelScale = 118/Math.max(1,Math.hypot(x,y));
    svg += `<path d="M${-1.13*x} ${-1.13*y}L${1.13*x} ${1.13*y}" stroke="var(--axis)" stroke-dasharray="4 3"/>
      <text x="${labelScale*x}" y="${labelScale*y+5}">${name}</text>`;
  });
  svg += `<circle r="3" fill="var(--text)"/>
    <path d="M0 0L${fx} ${fy}L${vx} ${vy}" stroke="var(--mint)" stroke-dasharray="3 3" fill="none" opacity=".7"/>
    <g class="pointer"><path d="M0 0L${vx} ${vy}" stroke="currentColor" stroke-width="3"/>
    <circle cx="${vx}" cy="${vy}" r="5" fill="currentColor" stroke="var(--vector-light)" stroke-width="1.5"/></g></svg>`;
  $("sphere").innerHTML = svg;
  $("axes").innerHTML = axis.map((n,i) => `<span><b>${"XYZ"[i]}</b> ${(Math.abs(n) < .0005 ? 0 : n).toFixed(3)}</span>`).join("");
}
