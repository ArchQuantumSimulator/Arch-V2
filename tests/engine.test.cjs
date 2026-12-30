// Run with node --test tests/engine.test.cjs (Node 20+), no dependencies.
const test = require("node:test");
const assert = require("node:assert/strict");
const {existsSync,readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");

const files = ["weights.js","src/qasm.js","src/model.js","src/engine.js"];
const {QASM, createModel, simulate, predictWord, decimalPrediction, pack} = vm.runInNewContext(
  files.map(p => readFileSync(join(__dirname,"..",p),"utf8")).join("\n") +
  "\n;({QASM, createModel, simulate, predictWord, decimalPrediction, pack:window.archDefault})",
  {window:{}, performance, atob, Math},
);
const model = createModel(pack);
const run = (text,settings) => simulate(model,QASM.parse(text),{readout:"all", ...settings});
function close(a,b,tol=1e-6) {
  assert.ok(Math.abs(a-b) < tol, `${a} != ${b}`);
}

test("bundle is validated before use", () => {
  const {parameters, rmse} = model.validate();
  assert.ok(parameters > 0);
  assert.ok(Number.isFinite(rmse));
  assert.throws(() => createModel({...pack,format:"other"}));
  const broken = structuredClone(pack);
  broken.heads[0].angle = "AAAA";
  assert.throws(() => createModel(broken), /length/);
  const bad = structuredClone(pack);
  const bytes = Buffer.from(bad.heads[1].basis,"base64");
  bytes.writeFloatLE(NaN);
  bad.heads[1].basis = bytes.toString("base64");
  assert.throws(() => createModel(bad),/Non-finite/);
});

test("registers, parameter expressions, gate expansion and validation", () => {
  const circuit = QASM.parse(`OPENQASM 2.0; include "qelib1.inc";
    gate pulse(t) a,b { rx(t/2) a; cx a,b; }
    qreg left[2]; qreg right[2]; creg c[4];
    pulse(2*pi+sin(0)) left, right;
    measure left[0] -> c[0]; measure left[1] -> c[1];
    measure right[0] -> c[2]; measure right[1] -> c[3];`);
  assert.equal(circuit.ops.length,4);
  close(circuit.ops[0].params[0],Math.PI);
  assert.equal(circuit.ops[3].qs.join(","),"1,3");
  for (const suffix of ["h q[2];", "cx q[0],q[0];", "rx(1/0) q[0];", "h q",
                         "creg c[2]; measure q -> c; x q[1];", "bad q[0];",
                         "gate loop a {loop a;} loop q[0];"]) {
    assert.throws(() => QASM.parse("qreg q[2];"+suffix));
  }
});

test("entanglement, phase, endianness, three-wire primitives and whole-circuit execution", () => {
  const bell = "qreg q[2]; h q[0]; cx q[0],q[1];";
  const a = run(bell);
  close(a.rows[0].p,0.5);
  close(a.rows[3].p,0.5);
  close(a.bloch[1][2],0);
  assert.equal(a.rows.reduce((sum,r) => sum+r.count,0),4096);
  assert.equal(JSON.stringify(run(bell).rows),JSON.stringify(a.rows));
  close(run("qreg q[2]; h q[0];").rows[2].p,0.5);
  close(run("qreg q[2];").rows[0].p,1);
  close(run("qreg q[1];h q; s q;").bloch[0][1],1);
  close(run("qreg q[1];h q; z q; h q;").rows[1].p,1);
  close(run("qreg q[3];x q[1];x q[2];ccx q[2],q[1],q[0];").rows[7].p,1);
  close(run("qreg q[3];x q[0];x q[2];cswap q[2],q[0],q[1];").rows[3].p,1);
});

// Independent dense application in declared wire order checks wire order,
// normalization, complex signs and the complete readout on nonadjacent wires.
function dense(program, mode) {
  const n = program.n;
  let state = Array.from({length:2**n}, (_,i) => [+(i === 0),0]);
  for (const op of program.ops) {
    let matrix = model.predict(op.name,op.params);
    if (mode === "learned") matrix = model.unitary(matrix);
    const masks = op.qs.map(q => 2**(n-1-q));
    const d = 2**masks.length;
    state = state.map((_,i) => {
      const row = masks.reduce((r,m) => 2*r+!!(i&m),0);
      let re = 0, im = 0;
      for (let col = 0; col < d; col++) {
        const k = masks.reduce((a,m,j) => col & (d >> (j+1)) ? a|m : a&~m,i);
        const [x,y] = state[k], a = matrix[row*d+col], b = matrix[d*d+row*d+col];
        re += a*x-b*y;
        im += a*y+b*x;
      }
      return [re,im];
    });
  }
  const norm = Math.hypot(...state.flat());
  return state.map(row => row.map(x => x / norm));
}

test("nonadjacent learned gates on disjoint pairs agree with independent dense probabilities", () => {
  const circuit = QASM.parse(`qreg q[6]; u3(0.12,1,0.7) q; h q[1];
    cy q[5],q[1]; cx q[4],q[0]; iswap q[2],q[3]; rxx(-0.27) q[0],q[4];
    ryy(1.23) q[3],q[2]; rzz(0.43) q[5],q[1]; crx(0.11) q[4],q[0];
    rz(pi/4) q[4]; swap q[1],q[5]; ch q[0],q[4]; rx(pi/6) q;`);
  for (const mode of ["learned","raw"]) {
    const expected = dense(circuit,mode);
    const {rows, bloch} = simulate(model,circuit,{mode,readout:"all"});
    let total = 0;
    for (const [i,row] of rows.entries()) {
      close(row.p,expected[i][0]**2+expected[i][1]**2,5e-6);
      total += row.p;
    }
    close(total,1,1e-12);
    for (let j = 0; j < circuit.n; j++) {
      const mask = 2**(circuit.n-1-j);
      let x=0,y=0,z=0;
      expected.forEach(([a,b],i) => {
        const [c,d] = expected[i^mask];
        x += a*c+b*d;
        y += (i&mask ? -1:1)*(a*d-b*c);
        z += (i&mask ? -1:1)*(a*a+b*b);
      });
      [x,y,z].forEach((v,k) => close(v,bloch[j][k],1e-6));
    }
  }
});

test("native neural readout preserves interference across entangle and uncompute", () => {
  for (const mode of ["learned","raw"]) {
    for (const [n,phase] of [[3,0],[3,Math.PI/3],[3,Math.PI],[4,0],[20,Math.PI/3],[100,0]]) {
      const gates = Array.from({length:n-1},(_,i) => `cx q[${i}],q[${i+1}];`);
      const turn = phase ? `rz(${phase}) q[${n-1}];` : "";
      const circuit = QASM.parse(`OPENQASM 3; qubit[${n}] q; h q[0];
        ${gates.join(" ")} ${turn} ${gates.reverse().join(" ")} h q[0];`);
      const result = simulate(model,circuit,{mode,shots:4096});
      const expected = Math.cos(phase/2)**2;
      const zeros = "0".repeat(n), flipped = "1"+zeros.slice(1);
      close(predictWord(result.distribution,zeros).p,expected);
      close(predictWord(result.distribution,flipped).p,1-expected);
      close(result.bloch[0][2],Math.cos(phase));
      close(result.bloch[0][1],-Math.sin(phase));
      assert.equal(result.rows.reduce((sum,row) => sum+row.count,0),4096);
      if (!phase || phase === Math.PI) {
        assert.equal(result.rows.length,1);
        assert.equal(result.rows[0].bits,phase ? flipped : zeros);
      }
    }
  }
});

test("returning to a nonadjacent pair respects reversed operands and intervening rotations", () => {
  const circuit = QASM.parse(`qreg q[4]; h q[3]; cx q[3],q[0]; h q[2];
    cz q[2],q[0]; rz(.2) q[0]; rx(.37) q[2]; x q[1];
    cz q[0],q[2]; h q[2]; cx q[3],q[0]; h q[3];`);
  const expected = dense(circuit,"learned");
  const {rows} = simulate(model,circuit,{readout:"all"});
  for (const [i,[re,im]] of expected.entries()) close(rows[i].p,re*re+im*im);
});

test("readout preserves multi-wire interference and reordered measurements", () => {
  const program = QASM.parse(`OPENQASM 3; qubit[3] q; bit[2] c;
    h q[0]; ry(pi/4) q[1]; rx(pi/6) q[2];
    cx q[0],q[1]; rz(-pi/3) q[0]; cx q[1],q[2];
    rz(pi/2) q[1]; h q[0]; cz q[0],q[2]; ry(pi/4) q[2]; rx(-pi/6) q[0];
    c[0] = measure q[2]; c[1] = measure q[0];`);
  for (const mode of ["learned","raw"]) {
    const expected = dense(program,mode);
    const {rows,distribution} = simulate(model,program,{mode,shots:1,readout:"all"});
    let tv = 0;
    for (const [i,[re,im]] of expected.entries()) {
      const r = rows[i];
      tv += Math.abs(r.p-re*re-im*im)/2;
      assert.equal(r.classical,r.bits[2]+r.bits[0]);
      close(predictWord(distribution,r.bits).p,r.p,1e-14);
    }
    assert.ok(tv < 1e-6, String(tv));
  }
});

test("prefix parity survives an attached wire and independent register resets", () => {
  for (const n of [3,8,20,100]) {
    const chain = Array.from({length:n-1},(_,i) => `cx q[${i}],q[${i+1}];`).join("\n");
    const program = QASM.parse(`OPENQASM 3; qubit spectator; qubit[${n+1}] q;
      x spectator; h q[0]; ${chain}
      cz q[${n-1}],q[${n}]; h q;`);
    const result = simulate(model,program,{shots:4096});
    const copy = structuredClone(result.distribution);
    for (const row of result.rows) {
      assert.equal(row.bits[0],"1");
      const ones = row.bits.slice(1,-1).split("1").length-1;
      assert.equal(ones%2,0);
    }
    const even = predictWord(copy,"1"+"0".repeat(n+1));
    const odd = predictWord(copy,"11"+"0".repeat(n));
    close(even.p*2**n,1,1e-4);
    assert.ok(odd.p < 1e-6*even.p);
    close(predictWord(copy,result.rows[0].bits).logP,result.rows[0].logP,1e-12);
  }
});

test("the native head scores each combined prefix for both shots and unobserved words", () => {
  const circuit = QASM.parse(`qreg q[3]; ry(1.1) q; cx q[0],q[1]; ry(.7) q[1];
    cz q[2],q[1]; cx q[0],q[2]; ry(.3) q;`);
  const weights = structuredClone(pack);
  const encode = values => Buffer.from(new Float32Array(values).buffer).toString("base64");
  weights.network.neural_readout_scale = encode([1]);
  function score(bias) {
    weights.network["readout_mlp.3"].bias = encode([bias,0]);
    const run = simulate(createModel(weights),circuit,{shots:1});
    const distribution = structuredClone(run.distribution);
    close(predictWord(distribution,run.rows[0].bits).logP,run.rows[0].logP,1e-12);
    return word => predictWord(distribution,word).logP;
  }
  const original = score(0), updated = score(.5);
  // A bias added after combining neighbors shifts the conditional log
  // odds by the same amount for every prefix, even on a one-shot run.
  for (const prefix of ["00","01","10","11"]) {
    const odds = fn => fn(prefix+"0")-fn(prefix+"1");
    close(odds(updated)-odds(original),.5*Math.tanh(1),1e-12);
  }
});

test("2,048 wires and 6,144 gates use only learned operators, including after replacement", () => {
  const n = 2048;
  const chain = Array.from({length:n-1},(_,i) => `cx q[${i}],q[${i+1}];`).join("\n");
  const circuit = QASM.parse(`qreg q[${n}]; h q[0]; ${chain} rz(0.12) q; t q;`);
  const calls = [];
  const neuralOnly = {
    forward(...args) { calls.push(args[1].length); return model.forward(...args); },
    reference() { throw Error("Reference gate called during inference"); },
  };
  const result = simulate(neuralOnly,circuit,{shots:65537});
  assert.deepEqual(calls,[6144]);
  assert.equal(result.rows.reduce((sum,r) => sum+r.count,0),65537);
  close(result.rows.find(r => r.bits === "0".repeat(n)).p,.5);
  close(result.rows.find(r => r.bits === "1".repeat(n)).p,.5);
  const changed = structuredClone(pack);
  const head = changed.heads[0], basis = Buffer.from(head.basis,"base64");
  const index = (head.gates.indexOf("H") * (6*pack.frequencies+7) + 6*pack.frequencies)*8*4;
  basis.writeFloatLE(basis.readFloatLE(index)+1,index);
  head.basis = basis.toString("base64");
  const updated = simulate(createModel(changed),circuit,{shots:4096});
  assert.ok(updated.rows.find(r => r.bits === "0".repeat(n)).p > .8);
});

test("reporting choices do not change the model or sampled counts", () => {
  const circuit = "qreg q[13]; h q;";
  const shots = 1050;
  const sampled = run(circuit,{shots,readout:"auto"});
  const all = run(circuit,{shots,readout:"all"});
  assert.equal(all.rows.length,8192);
  assert.ok(sampled.rows.length > 256);
  for (const row of sampled.rows) {
    const other = all.rows[parseInt(row.bits,2)];
    close(other.p,row.p);
    assert.equal(other.count,row.count);
  }
});

test("OpenQASM 3 and 2 versions of a controlled chain give identical results", () => {
  const q3 = `OPENQASM 3.0;
include "stdgates.inc";
const uint[32] N = 5;
qubit[N] q;
bit[N] c;
reset q;
h q[0];
for int i in [0:N-2] { ctrl @ x q[i],q[i+1]; }
c = measure q;`;
  const q2 = `OPENQASM 2.0;
include "qelib1.inc";
qreg q[5]; creg c[5];
h q[0];
cx q[0],q[1]; cx q[1],q[2]; cx q[2],q[3]; cx q[3],q[4];
measure q -> c;`;
  assert.equal(QASM.parse(q3).version,3);
  assert.equal(JSON.stringify(run(q3).rows),JSON.stringify(run(q2).rows));
});

test("OpenQASM 3 constants, aliases, modifiers, macros, and nontrivial bit mapping", () => {
  const r = run(`OPENQASM 3;
    const float[64] t = tau / 4;
    qubit[3] q;
    let ends = q[2] ++ q[0];
    gate pulse(θ) a,b { ry(θ) a; cx a,b; }
    pulse(t) ends[0],ends[1];
    inv @ pulse(π/2) ends[0],ends[1];
    negctrl @ x q[1],q[2];
    pow(2) @ x q[1];
    bit[2] out = measure ends;
  `);
  close(r.rows[1].p,1);
  assert.equal(r.measurements[0].bits,"10");
  assert.equal(r.measurements[0].count,4096);
  const scalar = run("OPENQASM 3; qubit a; qubit b; bit c; x a; h b; c = measure a;");
  assert.equal(scalar.measurements[0].bits,"1");
  assert.equal(scalar.measurements[0].count,4096);
  const loops = run("OPENQASM 3; qubit[4] q; for uint i in {0,2} x q[i]; x q[1:2:3];");
  close(loops.rows[15].p,1);
  const phase = run("OPENQASM 3; qubit a; gphase(pi/2);");
  close(phase.rows[0].p,1);
  close(phase.rows[1].p,0);
  const neg = run("OPENQASM 3; qubit[3] q; x q; ctrl(2) @ x q[2],q[0],q[1];");
  close(neg.rows[5].p,1);
  assert.throws(() => QASM.parse("OPENQASM 3; qubit q; bit c; c = measure q;\nx q;"), /Line 2.*terminal/);
  assert.throws(() => QASM.parse("OPENQASM 3; qubit q; for int i in [0:0:3] x q;"), /step/);
});

test("OpenQASM 3 single-bit feed-forward defers measurement until readout", () => {
  const teleported = run(`OPENQASM 3.0; qubit[3] q; bit[3] c;
    ry(pi/3) q[0]; h q[1]; cx q[1],q[2]; cx q[0],q[1]; h q[0];
    c[0] = measure q[0]; c[1] = measure q[1];
    if (c[1] == 1) { x q[2]; }
    if (c[0]) z q[2]; c[2] = measure q[2];`);
  close(teleported.rows.reduce((p,r) => p+(r.bits[2]==="1" ? r.p : 0),0),.25);
  close(teleported.bloch[2][0],Math.sin(Math.PI/3));
  close(teleported.bloch[2][1],0);
  close(teleported.bloch[2][2],.5);
  const result = run(`OPENQASM 3; qubit a; qubit b; bit c = measure a;
    if (!c) { x b; } else { h b; }`);
  close(result.rows[1].p,1);
});

test("progress tracks gates, readout passes and batched shot decisions without changing results", () => {
  // Advance the clock on each poll so intermediate reports are deterministic.
  let clock = 0;
  const tracked = vm.runInNewContext(
    readFileSync(join(__dirname,"..","src/model.js"),"utf8")+"\n"+
    readFileSync(join(__dirname,"..","src/engine.js"),"utf8")+"\n;simulate",
    {performance:{now:() => clock += 100}},
  );
  const circuit = QASM.parse("OPENQASM 3; qubit[3] q; bit c; h q; cx q[2],q[0]; c = measure q[1];");
  const settings = {shots:200000,seed:113};
  const events = [];
  const result = tracked(model,circuit,settings,e => events.push(e));
  const baseline = simulate(model,circuit,settings);
  assert.equal(JSON.stringify(result.rows),JSON.stringify(baseline.rows));
  assert.equal(JSON.stringify(result.measurements),JSON.stringify(baseline.measurements));
  const totals = {circuit:100, readout:6, sampling:600000, results:result.rows.length};
  assert.deepEqual([...new Set(events.map(e => e.stage))],Object.keys(totals));
  for (const [stage,total] of Object.entries(totals)) {
    const reports = events.filter(e => e.stage === stage);
    assert.equal(reports[0].done,0);
    assert.equal(reports.at(-1).done,total);
    let last = 0;
    for (const event of reports) {
      assert.equal(event.total,total);
      assert.ok(event.done >= last && event.done <= total);
      last = event.done;
    }
  }
  assert.ok(events.some(e => e.stage === "sampling" && e.done > 0 && e.done < settings.shots && !e.completedShots));
  assert.equal(events.at(-1).completedShots,settings.shots);
});

test("progress finishes for an empty circuit and one shot", () => {
  const events = [];
  const r = simulate(model,QASM.parse("qreg q[1];"),{shots:1, readout:"sampled"},e => events.push(e));
  assert.equal(events[0].done,0);
  assert.equal(events.at(-1).completedShots,1);
  assert.equal(r.rows[0].bits,"0");
});

test("every branch remains queryable independently of shot count and prefix length", () => {
  const circuit = QASM.parse("qreg q[9]; h q; cz q[5],q[7]; ry(0.3) q[0];");
  const indexed = simulate(model,circuit,{shots:1});
  const complete = simulate(model,circuit,{shots:1,readout:"all"});
  assert.equal(indexed.rows.length,1);
  assert.equal(complete.rows.length,512);
  for (const row of complete.rows) {
    const query = predictWord(indexed.distribution,row.bits);
    close(row.logP,query.logP,1e-12);
    assert.ok(query.p>0);
  }
  close(complete.rows.reduce((v,r) => v+r.p,0),1,1e-12);
  const rare = [{q:0,p:1,one:1e-24},{q:0,p:1e-26,one:1}];
  model.readout(new Float64Array(pack.dim),rare);
  assert.ok(rare[0].one>0 && rare[0].one<1e-23);
  assert.ok(rare[1].p>0 && rare[1].p<1e-25);
});

// Regenerate the 20-cycle test input when the external example is absent.
function rcsSource() {
  const lines = ["OPENQASM 3; qubit[100] q; bit[100] c;"];
  for (let q = 0; q < 100; q++) lines.push(`h q[${q}]; t q[${q}];`);
  for (let cycle = 0; cycle < 20; cycle++) {
    const k = cycle%5, layout = cycle%10;
    for (let i = 0; i < 100; i++) {
      const q = `q[${i}]`;
      const third = k === 2 ? `t ${q};` : `rz(-pi/4) ${q}; rx(pi/2) ${q}; rz(pi/4) ${q};`;
      lines.push(k === 3 ? `rx(1.178097) ${q}; rz(0.392699) ${q};` :
        k === 4 ? `ry(0.785398) ${q}; rz(1.047197) ${q};` :
        [`rx(pi/2) ${q};`,`ry(pi/2) ${q};`,third][(k+i)%3]);
    }
    for (let i = 0; i < 100; i++) {
      const stride = [1,1,10,10,10,13,19,23,31,43][layout];
      if (Math.floor(i/stride)%2 !== +(layout === 1 || layout === 3)) continue;
      const j = layout < 2 ? i-i%10+(i+1)%10 : layout === 4 ? i-i%10+10+(i+1)%10 :
        layout < 4 ? (i+10)%100 : i+stride;
      if (j >= 100) continue;
      lines.push(cycle%2 ? `cz q[${i}],q[${j}];` :
        `cx q[${i}],q[${j}]; rz(pi/${cycle%4 ? 3 : 4}) q[${j}]; cx q[${j}],q[${i}];`);
    }
  }
  return lines.join("\n")+"\nc = measure q;";
}

test("100-wire random circuit keeps every gate in one pass and gives distinct estimates", () => {
  const path = join(__dirname,"..","rcs_100q_20c.qasm");
  const source = existsSync(path) ? readFileSync(path,"utf8") : rcsSource();
  const circuit = QASM.parse(source);
  const calls = [];
  const monitored = {forward(n,ops,...args) {
    calls.push([n,ops.length]);
    return model.forward(n,ops,...args);
  }};
  const result = simulate(monitored,circuit,{shots:4096});
  assert.deepEqual(calls,[[100,5388]]);
  assert.equal(result.rows.reduce((sum,r) => sum+r.count,0),4096);
  const logs = result.rows.map(row => row.logP);
  assert.ok(logs.every(Number.isFinite));
  assert.ok(Math.max(...logs)-Math.min(...logs)>.01);
  const word = "10".repeat(50);
  const before = predictWord(result.distribution,word);
  assert.ok(before.p>0);
  const repeat = simulate(model,circuit,{shots:1,seed:99});
  assert.equal(predictWord(repeat.distribution,word).logP,before.logP);
  for (const key of ["mat_1q","mat_2q","final_mixers.0.qkv","obs_head.3","readout_mlp.3"]) {
    const changed = structuredClone(pack);
    const layer = changed.network[key];
    layer.weight = Buffer.alloc(Buffer.from(layer.weight,"base64").length).toString("base64");
    const next = simulate(createModel(changed),circuit,{shots:1});
    assert.notEqual(predictWord(next.distribution,word).logP,before.logP,key);
  }
});

test("very wide predictions preserve full bitstrings and display below the normal exponent range", () => {
  const wire = Array.from({length:4096},(_,i) => i);
  const decoder = wire.map(() => ({base:{p:.5,one:.5},inputs:[]}));
  const bits = "0011".repeat(1024);
  const row = predictWord({wire,decoder,readBits:[]},bits);
  assert.equal(row.bits,bits);
  close(row.logP,-4096*Math.LN2,1e-8);
  assert.match(decimalPrediction(row.logP),/e-1234$/);
  assert.match(decimalPrediction(row.logP/2),/e-617$/);
  assert.equal(decimalPrediction(-Infinity),"0");
});
