"use strict";
function example(n, body) {
  return `OPENQASM 2.0;
include "qelib1.inc";

qreg q[${n}];
creg c[${n}];

${body}

measure q -> c;`;
}
function ghz(n) {
  return example(n, "h q[0];\n" + Array.from({length:n-1},(_,i) => `cx q[${i}], q[${i+1}];`).join("\n"));
}
const presets = {
  "Phase interference": `OPENQASM 3.0;
include "stdgates.inc";

qubit[3] q;
bit[3] c;

// Prepare
h q[0];
ry(pi/4) q[1];
rx(pi/6) q[2];

// Entangle
cx q[0], q[1];
rz(-pi/3) q[0];
cx q[1], q[2];

// Interfere
rz(pi/2) q[1];
h q[0];
cz q[0], q[2];
ry(pi/4) q[2];
rx(-pi/6) q[0];

c = measure q;`,
  "Bell pair": ghz(2),
  "GHZ state": ghz(4),
  "Grover search": example(2, "h q;\ncz q[0], q[1];\nh q;\nx q;\ncz q[0], q[1];\nx q;\nh q;"),
  "Fourier transform": example(3, `x q[0];
x q[2];
h q[0];
cp(pi/2) q[1], q[0];
cp(pi/4) q[2], q[0];
h q[1];
cp(pi/2) q[2], q[1];
h q[2];
swap q[0], q[2];`),
  "Teleportation": `OPENQASM 3.0;
include "stdgates.inc";

qubit[3] q;
bit[3] c;

ry(pi/3) q[0];
h q[1];
cx q[1], q[2];

cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];

if (c[1]) x q[2];
if (c[0]) z q[2];
c[2] = measure q[2];`,
  "GHZ · 2,048 qubits": `OPENQASM 3.0;
include "stdgates.inc";

const uint N = 2048;
qubit[N] q;
bit[N] c;

h q[0];
for int i in [0:N-2] {
    ctrl @ x q[i], q[i+1];
}

c = measure q;`,
  "New circuit · 3.0": 'OPENQASM 3.0;\ninclude "stdgates.inc";\n\nqubit[3] q;\n',
  "New circuit · 2.0": "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n\nqreg q[3];\n",
};
let program, result, worker, previewTimer, toastTimer;
let active, candidate, previous, issue;
let zoom = 1, settings = {mode:"learned", seed:42, readout:"auto"};
function load(key, fallback) {
  try { return JSON.parse(localStorage.getItem("arch-v2."+key)) ?? fallback; }
  catch { return fallback; }
}
function store(key, value) {
  try {
    if (value === null) localStorage.removeItem("arch-v2."+key);
    else localStorage.setItem("arch-v2."+key, JSON.stringify(value));
    return true;
  } catch { return false; }
}
const historyList = load("history", []);
const number = n => n.toLocaleString("en-US");
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 4500);
}
function dialog(title, html, wide = false) {
  $("modalTitle").textContent = title;
  $("modalBody").innerHTML = html;
  $("modal").classList.toggle("wide", wide);
  $("modal").showModal();
}
$("close").onclick = () => $("modal").close();
$("modal").onclick = e => {
  const rect = $("modal").getBoundingClientRect();
  if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) $("modal").close();
};
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme").innerHTML = icon(theme === "light" ? "moon" : "sun");
}
setTheme(load("theme","dark"));
$("theme").onclick = () => {
  setTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light");
  store("theme",document.documentElement.dataset.theme);
};
function page(name) {
  $("toast").hidden = true;
  for (const key of ["sim","weights","history"]) {
    $(key+"Page").hidden = key !== name;
    $(key+"Tab").setAttribute("aria-current",key === name ? "page" : "false");
  }
  if (name === "weights") showWeights();
  if (name === "history") showHistory();
}
for (const name of ["sim","weights","history"]) $(name+"Tab").onclick = () => page(name);
$("active").onclick = () => page("weights");

function download(name, data, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([data], {type}));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
function readFile(id, onFile) {
  const input = $(id);
  input.onchange = async () => {
    const file = input.files[0];
    input.value = "";
    if (!file) return;
    try { await onFile(file); }
    catch (error) { toast(error.message); }
  };
}
function snapshot() {
  return {name:$("circuitName").textContent, source:$("source").value,
          settings:{...settings}, shots:$("shots").valueAsNumber};
}
function saveDraft() { store("draft",snapshot()); }
function showHistory() {
  $("clearHistory").disabled = !historyList.length;
  $("history").innerHTML = historyList.length ? historyList.map((h,i) => `
    <section class="panel run-row">
      <div><h2>${escapeHTML(h.name)}</h2><p>${new Date(h.time).toLocaleString()} · ${escapeHTML(h.label)} · Step ${number(h.step)}</p></div>
      <span class="spacer"></span>
      <span>${number(h.n)} qubits · ${number(h.shots)} shots · ${number(h.outcomes)} outcomes</span>
      <button class="outline" data-history="${i}">Reopen ${icon("arrow")}</button>
    </section>`).join("") :
    '<section class="panel guide">Run a circuit to save its source and settings here.</section>';
}
$("history").onclick = e => {
  const button = e.target.closest("[data-history]");
  if (!button) return;
  const {name, source, settings:config, shots} = historyList[button.dataset.history];
  settings = {...config};
  $("shots").value = shots;
  page("sim");
  setSource(name, source, false);
};
$("clearHistory").onclick = () => {
  if (confirm("Clear saved run history in this browser?")) {
    historyList.length = 0;
    store("history",null);
    showHistory();
  }
};

function checked(pack) {
  const report = createModel(pack).validate();
  return {pack, ...report};
}
function showWeights() {
  function card(item, status, buttons) {
    const {pack, parameters, rmse} = item;
    return `<section class="panel model-card">
      <div class="model-label">${icon("chip")}<h2>${escapeHTML(pack.label)}</h2><span class="tag">${status}</span></div>
      <dl>
        <div><dt>Training step</dt><dd>${number(pack.step)}</dd></div>
        <div><dt>Epoch</dt><dd>${number(pack.epoch)}</dd></div>
        <div><dt>Neural weights</dt><dd>${number(parameters)}</dd></div>
        <div><dt>Features per wire</dt><dd>${pack.dim}</dd></div>
        <div><dt>Gate RMSE</dt><dd>${rmse.toExponential(3)}</dd></div>
      </dl>
      <div class="actions">${buttons}</div></section>`;
  }
  let html = "";
  if (candidate) {
    html += card(candidate,"Preview",`<button class="primary" id="activate">Activate weights</button><button class="outline" id="discard">Discard</button>
      ${active && candidate.rmse > active.rmse ? '<span class="warn">Higher gate error than the active model</span>' : ""}`);
  }
  if (active) {
    html += card(active,active.pack === window.archDefault ? "Active · bundled" : "Active",`
      <button id="export" class="outline">${icon("download")} Export weights</button>
      ${previous ? '<button class="outline" id="undo">Undo change</button>' : ""}
      ${active.pack !== window.archDefault && window.archDefault ? '<button id="restore" class="outline">Restore bundled weights</button>' : ""}`);
  }
  $("weightsInfo").innerHTML = html + '<p>Gate RMSE measures raw prediction error on 29 primitive gates at fixed test angles. It does not measure circuit fidelity.</p>';
  if ($("export")) $("export").onclick = () => download(active.pack.label+".arch.json",JSON.stringify(active.pack),"application/json");
  if ($("activate")) $("activate").onclick = () => activate(candidate);
  if ($("discard")) $("discard").onclick = () => { candidate = null; showWeights(); };
  if ($("restore")) $("restore").onclick = () => activate(checked(window.archDefault));
  if ($("undo")) $("undo").onclick = () => activate(previous);
}
function activate(item, initial = false) {
  cancel();
  previous = active;
  active = item;
  candidate = null;
  $("active").innerHTML = icon("chip") + escapeHTML(active.pack.label);
  if (!initial) {
    const ok = store("weights",active.pack === window.archDefault ? null : active.pack);
    if (!ok) store("weights", null);
    toast(ok ? "Weights activated. Run again to see updated predictions." : "Weights active for this session only. Export a copy to keep them.");
    clearResult("Weights changed");
    showWeights();
    $("run").disabled = !program;
  }
}
$("import").onclick = () => $("weightFile").click();
readFile("weightFile", async file => {
  candidate = null;
  showWeights();
  if (file.name.toLowerCase().endsWith(".pt")) throw Error("Convert .pt with export_weights.py first.");
  candidate = checked(JSON.parse(await file.text()));
  showWeights();
});

// Serialize only our own functions. QASM and weight data always travel as data.
const workerURL = URL.createObjectURL(new Blob([`"use strict";
  ${gelu.toString()}
  ${readoutBit.toString()}
  ${createModel.toString()}
  ${conditionalProbabilities.toString()}
  ${simulate.toString()}
  let model;
  onmessage = ({data}) => {
    try {
      if (data.pack) model = createModel(data.pack);
      const result = simulate(model, data.program, data.settings, progress => postMessage({progress}));
      postMessage({result});
    } catch (error) { postMessage({error: error.message}); }
  };`],{type:"text/javascript"}));
let busy = false, elapsedTimer;
function setPercent(stage, percent) {
  $(stage+"Progress").value = percent;
  $(stage+"Percent").textContent = percent+"%";
}
function showProgress({stage, done, total, status, completedShots, states, samplingBit}, shots) {
  if (stage !== "results") {
    // Reserve 100% for a completed stage, even on large workloads.
    const percent = done >= total ? 100 : Math.min(99.9, Math.floor(1000*done/total)/10);
    setPercent(stage,percent);
  }
  let text;
  if (stage === "circuit" || stage === "readout") {
    text = status;
  } else if (stage === "sampling") {
    if (!completedShots) {
      text = "Sampling bit "+number(samplingBit)+" of "+number(program.n)+" · "+number(shots)+" shots";
    } else if (completedShots === shots) {
      text = number(shots)+" shots complete · "+number(states)+" states listed";
    } else {
      text = number(completedShots)+" / "+number(shots)+" shots complete";
    }
  } else {
    text = done === total ? "Loading results…" : "Preparing "+number(total)+" results…";
  }
  $("activity").textContent = text;
}
function markBusy(value) {
  busy = value;
  clearInterval(elapsedTimer);
  $("runProgress").hidden = !value;
  if (value) {
    for (const stage of ["circuit","readout","sampling"]) setPercent(stage,0);
    $("activity").textContent = "Preparing circuit…";
    const started = performance.now();
    $("elapsed").textContent = "0.0 s";
    elapsedTimer = setInterval(() => {
      $("elapsed").textContent = ((performance.now()-started)/1000).toFixed(1)+" s";
    }, 200);
  }
  $("run").innerHTML = value ? icon("stop")+"Stop" : icon("play")+"Run circuit";
  $("run").disabled = !value && (!program || !active);
  $("online").innerHTML = "<i></i>" + (value ? "Running" : "Local engine");
}
function cancel() {
  worker?.terminate();
  worker = null;
  markBusy(false);
}
function clearResult(message = "") {
  result = null;
  $("notice").textContent = message;
  $("chartPages").hidden = true;
  $("earlierBars").onclick = $("laterBars").onclick = null;
  for (const id of ["chart","sphere","legend","axes","duration","inference","shotResult"]) $(id).replaceChildren();
  for (const id of ["csv","inspect","states","metric","wire"]) $(id).disabled = true;
  $("chart").textContent = message ? "Run the circuit to refresh the distribution." : "";
}
function showShots({measurements, rows, shots}) {
  let best, ties = 0;
  for (const row of measurements ?? rows) {
    if (!best || row.count > best.count) {
      best = row;
      ties = 1;
    } else if (row.count === best.count) ties++;
  }
  const label = shots === 1 ? "Shot result" : ties > 1 ? "Tied for first" : "Most frequent";
  const frequency = (best.count / shots).toLocaleString("en-US", {
    style:"percent", maximumFractionDigits:2, maximumSignificantDigits:4,
  });
  const details = ties > 1 ? number(ties)+" outcomes · "+number(best.count)+(best.count === 1 ? " shot each" : " shots each")
    : number(best.count)+" of "+number(shots)+(shots === 1 ? " shot" : " shots");
  $("shotResult").innerHTML = `<span>${label}</span><code>${best.bits}</code>
    <span class="spacer"></span><span>${details}</span><strong>${frequency}</strong>`;
}
function drawResult() {
  if (!result) return;
  for (const id of ["csv","inspect","states","metric","wire"]) $(id).disabled = false;
  $("classical").hidden = !result.measurements;
  if (["count","classical"].includes($("metric").value)) {
    $("metric").value = result.measurements ? "classical" : "count";
  }
  showShots(result);
  drawChart(result);
  drawSphere(result);
  $("notice").textContent = program.deferred ? "Deferred measurement" : result.complete ? "" : "Observed states";
  const time = ms => ms < 1000 ? Math.max(.1,ms).toFixed(1)+" ms" : (ms/1000).toFixed(2)+" s";
  $("inference").textContent = "Inference "+time(result.inferenceMs);
  $("duration").innerHTML = icon("clock") + time(result.runtime)+" total";
}
function run(save = false) {
  if (!program || !active) return;
  if (busy) cancel();
  const shots = $("shots").valueAsNumber;
  if (!Number.isSafeInteger(shots) || shots < 1) {
    toast("Enter a positive whole number of shots.");
    $("shots").focus();
    return;
  }
  const entry = snapshot();
  clearResult();
  const first = !worker;
  if (first) worker = new Worker(workerURL);
  const current = worker;
  markBusy(true);
  $("notice").textContent = "Running…";
  function failed(message) {
    if (current !== worker) return;
    cancel();
    clearResult("Run failed");
    toast(message || "The browser stopped the computation.");
  }
  worker.onerror = e => failed(e.message);
  worker.onmessage = ({data}) => {
    if (current !== worker) return;
    if (data.error) return failed(data.error);
    if (data.progress) return showProgress(data.progress,shots);
    result = data.result;
    markBusy(false);
    drawResult();
    if (save) {
      historyList.unshift({...entry, n:program.n, outcomes:result.measurements?.length ?? result.outcomes,
        label:active.pack.label, step:active.pack.step, time:Date.now()});
      if (!store("history",historyList)) toast("Storage full. This run is in session history only.");
    }
  };
  worker.postMessage({program, pack:first ? active.pack : null, settings:{...settings,shots}});
}
function runFull() {
  if (busy) {
    cancel();
    clearResult("Stopped");
    return;
  }
  if (previewTimer) { preview(); saveDraft(); }
  run(true);
}
$("run").onclick = runFull;
$("shots").oninput = () => {
  cancel();
  clearResult("Shots changed");
  if ($("shots").validity.valid && $("shots").value) saveDraft();
};
$("metric").onchange = () => drawChart(result);
$("wire").onchange = () => drawSphere(result);

function redraw() {
  if (!$("simPage").hidden) drawCircuit(program,zoom);
}
function changeZoom(value) {
  zoom = value;
  $("zoom").textContent = Math.round(zoom*100)+"%";
  redraw();
}
$("zoomIn").onclick = () => changeZoom(zoom*1.2);
$("zoomOut").onclick = () => changeZoom(zoom/1.2);
$("zoom").onclick = () => changeZoom(1);
$("expand").onclick = () => {
  const large = document.querySelector(".diagram").classList.toggle("expanded");
  $("expand").innerHTML = icon(large ? "close" : "expand");
};
new ResizeObserver(() => { redraw(); if (result && !$("simPage").hidden) drawChart(result); })
  .observe($("diagram"));
function pointToSource(e) {
  const gate = e.target.closest("[data-index]");
  if (!gate || !program) return;
  const {start,end,line} = program.ops[+gate.dataset.index];
  const edit = $("source");
  edit.focus();
  edit.setSelectionRange(start,end);
  edit.scrollTop = line*parseFloat(getComputedStyle(edit).lineHeight) - edit.clientHeight/2;
}
$("diagram").onclick = pointToSource;
$("diagram").onkeydown = e => { if (e.key === "Enter") pointToSource(e); };

let drag;
$("sphere").onpointerdown = e => {
  drag = [e.clientX,e.clientY];
  $("sphere").setPointerCapture(e.pointerId);
};
$("sphere").onpointermove = e => {
  if (!drag || !result) return;
  azimuth += (e.clientX-drag[0])*.012;
  tilt += (e.clientY-drag[1])*.012;
  drag = [e.clientX,e.clientY];
  drawSphere(result);
};
$("sphere").onlostpointercapture = () => { drag = null; };
$("sphere").ondblclick = () => { azimuth = .55; tilt = -.36; if (result) drawSphere(result); };
$("sphere").onkeydown = e => {
  if (!result || !e.key.startsWith("Arrow")) return;
  e.preventDefault();
  azimuth += (e.key === "ArrowRight")*.12 - (e.key === "ArrowLeft")*.12;
  tilt += (e.key === "ArrowDown")*.12 - (e.key === "ArrowUp")*.12;
  drawSphere(result);
};

const source = $("source");
function syncScroll() {
  $("lines").style.transform = `translateY(${-source.scrollTop}px)`;
  $("code").style.transform = `translate(${-source.scrollLeft}px,${-source.scrollTop}px)`;
}
function cursor() {
  const prefix = source.value.slice(0,source.selectionStart);
  $("cursor").textContent = `Ln ${prefix.split("\n").length}, Col ${prefix.length-prefix.lastIndexOf("\n")}`;
}
function preview() {
  clearTimeout(previewTimer);
  previewTimer = null;
  issue = null;
  try {
    program = QASM.parse(source.value);
    $("version").textContent = program.version + ".0";
    $("summary").innerHTML = `<span>${number(program.n)} qubit${program.n === 1 ? "" : "s"}</span><i></i><span>${number(program.ops.length)} gates</span>`;
    $("valid").innerHTML = icon("check")+"Valid circuit";
    const wire = +$("wire").value;
    $("wire").innerHTML = program.labels.map((s,i) => `<option value="${i}">${s}</option>`).join("");
    $("wire").value = wire < program.n ? wire : 0;
  } catch (error) {
    issue = error;
    program = null;
    $("version").textContent = "";
    $("summary").textContent = "";
    $("valid").textContent = error.message;
  }
  $("engine").textContent = settings.mode === "raw" ? "Neural network · raw" : "Neural network";
  $("cursor").hidden = !!issue;
  $("valid").classList.toggle("error",!!issue);
  $("run").disabled = !program || !active;
  $("add").disabled = !program;
  redraw();
}
source.onscroll = syncScroll;
source.oninput = () => {
  cancel();
  clearResult("Source changed");
  highlight(source.value);
  syncScroll();
  cursor();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(() => { preview(); saveDraft(); },160);
};
source.onkeyup = source.onclick = source.onselect = cursor;
function setSource(name, text, auto = true) {
  cancel();
  clearResult(auto ? "" : "Ready to run");
  $("metric").value = "count";
  $("circuitName").textContent = name;
  source.value = text;
  source.setSelectionRange(0,0);
  source.scrollTop = source.scrollLeft = 0;
  $("diagram").scrollLeft = $("diagram").scrollTop = 0;
  $("wire").value = 0;
  zoom = 1;
  $("zoom").textContent = "100%";
  highlight(text);
  cursor();
  syncScroll();
  preview();
  saveDraft();
  if (auto) run();
}
function toggleMenu(visible) {
  $("examples").hidden = !visible;
  $("preset").setAttribute("aria-expanded",String(visible));
}
$("examples").innerHTML = Object.keys(presets).map(name => `<button>${name}</button>`).join("");
$("preset").onclick = () => toggleMenu($("examples").hidden);
$("examples").onclick = e => {
  if (!e.target.matches("button")) return;
  const name = e.target.textContent;
  toggleMenu(false);
  setSource(name,presets[name],!name.startsWith("New circuit") && settings.readout !== "all");
};
document.addEventListener("click",e => { if (!e.target.closest(".menu-wrap")) toggleMenu(false); });
$("open").onclick = () => $("qasmFile").click();
readFile("qasmFile", async file => setSource(file.name.replace(/\.(qasm3?|txt)$/i,""),await file.text(),false));
$("save").onclick = () => download($("circuitName").textContent+".qasm",source.value);
$("add").onclick = () => {
  if (previewTimer) preview();
  if (!program) return;
  dialog("Insert gate",`<form id="gateForm">
    <label>Gate<select id="gateType">${[...QASM.specs].map(([name,{arity}]) => `<option ${arity > program.n ? "disabled" : ""}>${name}</option>`).join("")}</select></label>
    <div id="gateArgs"></div>
    <p>Inserts a gate at the end of the circuit, before measurement.</p>
    <button class="primary">Insert gate</button></form>`);
  function fields() {
    const {arity,angles} = QASM.specs.get($("gateType").value);
    const options = program.labels.map(v => `<option>${v}</option>`).join("");
    $("gateArgs").innerHTML = Array.from({length:arity},(_,i) => `<label>Wire ${i+1}<select id="arg${i}">${options}</select></label>`).join("") +
      Array.from({length:angles},(_,i) => `<label>Angle ${"θφλ"[i]}<input id="param${i}" value="pi/4" required></label>`).join("");
    for (let i = 0; i < arity; i++) $("arg"+i).selectedIndex = i;
  }
  fields();
  $("gateType").onchange = fields;
  $("gateForm").onsubmit = e => {
    e.preventDefault();
    const name = $("gateType").value;
    const {arity,angles} = QASM.specs.get(name);
    const args = Array.from({length:arity},(_,i) => $("arg"+i).value);
    const params = Array.from({length:angles},(_,i) => $("param"+i).value);
    const command = (name === 'U' && program.version === 3 ? 'U' : name.toLowerCase())+(angles ? "("+params.join(", ")+")" : "")+" "+args.join(", ")+";\n";
    const at = program.measureStart, text = (at && source.value[at-1] !== "\n" ? "\n" : "") + command;
    try { QASM.parse(source.value.slice(0,at)+text+source.value.slice(at)); }
    catch (err) { $("gateForm").querySelector("p").textContent = err.message; return; }
    $("modal").close();
    source.setRangeText(text,at,at,"end");
    source.oninput();
    source.focus();
    source.scrollTop = source.scrollHeight;
  };
};
$("settings").onclick = () => {
  dialog("Run settings",`<form id="config">
    <label>Gate prediction<select id="mode"><option value="learned">Neural · orthonormalized</option><option value="raw">Neural · raw operators</option></select></label>
    <p>Both modes run the full circuit through the network once. Orthonormalization stabilizes the predicted local operators. Raw mode uses them directly.</p>
    <label>Readout<select id="readout"><option value="auto">Indexed predictions</option><option value="all">Full export · all 2ⁿ rows</option></select></label>
    <p>Indexed mode plots all observed results. View states can look up or page through any of the 2ⁿ predictions. Full export builds all 2ⁿ rows in memory and can exhaust the browser. This choice only affects reporting.</p>
    <label>Sampling seed<input id="seed" type="number" step="1" value="${settings.seed}" required></label>
    <button class="primary">Apply settings</button></form>`);
  $("mode").value = settings.mode;
  $("readout").value = settings.readout === "all" ? "all" : "auto";
  $("config").onsubmit = e => {
    e.preventDefault();
    settings = {mode:$("mode").value,readout:$("readout").value,seed:$("seed").valueAsNumber};
    cancel();
    clearResult("Settings changed");
    preview();
    saveDraft();
    $("modal").close();
  };
};

$("guide").onclick = () => {
  dialog("Simulator guide",`<h3>Build a circuit</h3>
    <p>Choose an example from the circuit name menu, open a .qasm file, or edit the source. Use + to add a gate. Click any gate to select its source.</p>
    <h3>Run and inspect</h3>
    <p>Press Ctrl / ⌘ + Enter to run. Progress shows neural inference stages, readout preparation and the percentage of shot bits decided. Many shots share a prefix, so the completed shot count can jump in batches.</p>
    <p>The result below the circuit shows the most frequent measured bitstring and its share of shots. Click a bar for its predicted probability and shot count. Drag the Bloch sphere to rotate it and double-click to reset.</p>
    <p>Bits are ordered from the first declared qubit on the left. Start in |0…0⟩. Measurements are optional and terminal on each wire. Partial or reordered measurements default to Classical shots. Assigned bits are ordered by classical declaration.</p>
    <h3>OpenQASM 2.0 and 3.0</h3>
    <p>The header sets the version. Use the 3.0 GHZ example for typed registers, controls and loops. Single-bit if / else gates use deferred measurement as in the teleportation example. The diagram and estimated Bloch vectors describe the circuit before final measurement. General classical programs, wire reuse after measurement and hardware timing are outside this subset.</p>
    <h3>Neural execution</h3>
    <p>Shots count observations. When every result occurs once, select Magnitude to compare the square roots of the predicted probabilities. The range covers all listed states. Page through the chart or choose View states → All states to look up any bitstring. Point to a numbered bar for its full bitstring.</p>
    <p>The network processes the circuit once. The measurement head uses the bits already drawn to predict the next bit. Shots that share those bits reuse the prediction. The estimates can miss correlations across several wires. Stop cancels a running job.</p>
    <p>Weights, source and history stay in this browser when storage is available. Save QASM and export weights for portable copies.</p>`);
};
function exportCSV() {
  if (!result) return;
  const rows = result.rows.map(r => [r.bits,r.count,decimalPrediction(r.logP),decimalPrediction(r.logP/2),r.logP,r.classical ?? r.bits].join(","));
  download($("circuitName").textContent+".csv","bits,shots,predicted_probability,predicted_magnitude,ln_probability,readout_bits\n"+rows.join("\n"),"text/csv");
}
$("csv").onclick = exportCSV;
function states(bits = "") {
  if (!result) return;
  dialog("Basis states",`<div class="actions">
    <select id="whichStates" aria-label="States to display">
      <option value="results">${result.complete ? "Exported states" : "Observed states"}</option>
      <option value="all">All 2^${result.distribution.wire.length} states</option>
    </select>
    <input id="filter" type="search" placeholder="Filter bits" aria-label="Filter bits" value="${bits}">
    <button class="outline" id="saveCSV" title="Download rows returned by this run">${icon("download")} Run CSV</button></div>
    <p id="rowCount"></p><div class="table-list"><table>
    <thead><tr><th>State</th>${result.measurements ? "<th>Readout</th>" : ""}<th>Shots</th><th>Predicted probability</th><th>Magnitude</th><th>ln P</th></tr></thead>
    <tbody id="rows"></tbody></table></div><div class="actions" id="pages"></div>`,true);
  $("saveCSV").onclick = exportCSV;
  const distribution = result.distribution, width = distribution.wire.length;
  const counts = new Map(result.rows.map(r => [r.bits,r.count]));
  const pageSize = 100n;
  function render(offset = 0n) {
    const filter = $("filter").value.trim();
    const all = $("whichStates").value === "all";
    const field = $("metric").value === "classical" ? "classical" : "bits";
    let visible = [], total;
    if (all) {
      const remaining = width-filter.length;
      total = remaining < 0 || /[^01]/.test(filter) ? 0n : 1n << BigInt(remaining);
      for (let i = offset; i < total && i < offset+pageSize; i++) {
        const word = filter+(remaining ? i.toString(2).padStart(remaining,"0") : "");
        visible.push(predictWord(distribution,word,counts.get(word) || 0));
      }
    } else {
      const data = result.rows.filter(r => r[field].includes(filter));
      total = BigInt(data.length);
      visible = data.slice(Number(offset),Number(offset+pageSize));
    }
    const upper = offset+BigInt(visible.length);
    $("rowCount").textContent = total ? number(offset+1n)+"–"+number(upper)+" of "+number(total)+" matching" :
      all ? "Enter a binary prefix or complete bitstring." : "No matching results. Select all states to include zero-shot predictions.";
    $("rows").innerHTML = visible.map(r => `<tr><td>${r.bits}</td>${result.measurements ? `<td>${r.classical}</td>` : ""}<td>${number(r.count)}</td><td>${decimalPrediction(r.logP)}</td><td>${decimalPrediction(r.logP/2)}</td><td>${r.logP}</td></tr>`).join("");
    $("pages").innerHTML = total <= pageSize ? "" : `<button class="outline" id="backPage" ${offset ? "" : "disabled"}>Previous</button>
      <button class="outline" id="nextPage" ${upper < total ? "" : "disabled"}>Next</button>`;
    if ($("backPage")) {
      $("backPage").onclick = () => render(offset-pageSize);
      $("nextPage").onclick = () => render(offset+pageSize);
    }
  }
  $("whichStates").onchange = () => {
    $("filter").placeholder = $("whichStates").value === "all" ? "Binary prefix or exact word" : "Filter bits";
    $("filter").value = "";
    render();
  };
  $("filter").oninput = () => render();
  render();
}
$("chart").onclick = e => { const b = e.target.closest("[data-bits]"); if (b) states(b.dataset.bits); };
$("states").onclick = $("inspect").onclick = () => states();

document.addEventListener("keydown", e => {
  if ($("modal").open) return;
  if (e.key === "Escape") {
    toggleMenu(false);
    document.querySelector(".diagram").classList.remove("expanded");
    $("expand").innerHTML = icon("expand");
  }
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !$("simPage").hidden) {
    e.preventDefault();
    runFull();
  }
});

const saved = load("weights",null);
try {
  activate(checked(saved || window.archDefault),true);
} catch (error) {
  toast("Cannot load weights. "+error.message);
  if (saved && window.archDefault) activate(checked(window.archDefault),true);
}
const draft = load("draft",null);
if (draft) {
  settings = draft.settings;
  $("shots").value = draft.shots || 4096;
  const startup = draft.source === presets["Phase interference"] && draft.shots === 4096;
  setSource(draft.name,draft.source,startup);
} else {
  setSource("Phase interference",presets["Phase interference"]);
}
