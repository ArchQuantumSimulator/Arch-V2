// Circuit execution is independent of the UI and of the Python training project.
function simulate(model, program, {shots = 4096, seed = 42, mode = "learned", readout = "auto", maxRows = Infinity}, onProgress,schedule) {
  const started = performance.now();
  const {n} = program;
  const ops = program.ops;
  // Sampling returns every observation unless the caller requests a ranked
  // subset. Full enumeration always includes zero-shot words in basis order.
  const enumerate = readout === "all";
  const limited = !enumerate && maxRows < shots;

  // Circuit progress follows completed inference stages. The network
  // receives the complete lowered sequence once, independent of shots.
  let stage, total, done = 0, lastReport = -Infinity;
  let completedShots = 0, states = 0, samplingBit = 0, status = "";
  function report(value, force = false) {
    if (!onProgress) return;
    const now = performance.now();
    if (!force && now - lastReport < 70) return;
    lastReport = now;
    onProgress({stage, done:value, total, completedShots, states, samplingBit, status});
  }
  function begin(name, size) {
    stage = name;
    total = size;
    done = 0;
    report(0,true);
  }
  status = "Encoding circuit";
  begin("circuit",100);

  // Mulberry32 with an explicit unsigned seed, independent of browser randomness.
  function random() {
    seed = (seed + 0x6D2B79F5) >>> 0;
    return sampleRandom(seed);
  }

  // Draw an exact binomial split. Geometric gaps skip long deterministic
  // stretches without dropping the low-probability branch.
  function splitShots(count, zero, one) {
    if (count === 1) {
      seed = (seed+0x6D2B79F5) >>> 0;
      return 1-singleBit(seed,zero,one);
    }
    if (!count || !zero) return 0;
    if (!one) return count;
    const p = Math.min(zero, one)/(zero+one);
    let minority = 0;
    if (p < .08) {
      const logMiss = Math.log1p(-p);
      for (let i = 0; i < count;) {
        if (onProgress && i && (minority & 65535) === 0) report(done+i);
        i += 1 + Math.floor(Math.log1p(-random())/logMiss);
        if (i <= count) minority++;
      }
    } else {
      for (let s = 0; s < count; s++) {
        if (onProgress && s && (s & 65535) === 0) report(done+s);
        if (random() < p) minority++;
      }
    }
    return zero <= one ? minority : count-minority;
  }

  function primitives({name, qs, params}) {
    if (qs.length < 3) return [{name, qs, params}];
    const [a,b,t] = qs;
    const sequence = [
      ["H",t], ["CX",b,t], ["TDG",t], ["CX",a,t], ["T",t], ["CX",b,t],
      ["TDG",t], ["CX",a,t], ["T",b], ["T",t], ["H",t], ["CX",a,b],
      ["T",a], ["TDG",b], ["CX",a,b],
    ];
    if (name === "CSWAP") {
      sequence.unshift(["CX",t,b]);
      sequence.push(["CX",t,b]);
    }
    return sequence.map(([name,...qs]) => ({name, qs, params: []}));
  }

  const batch = ops.flatMap(primitives);
  const {bloch,wire,decoder,prefix,projected,amplitudes} = model.forward(n,batch,mode,(fraction,label) => {
    status = label;
    const amount = Math.round(100*fraction);
    report(amount,amount !== done);
    done = amount;
  },value => {
    if (stage !== "readout") {
      status = "Preparing neural readout";
      begin("readout",2*n);
    }
    status = value < n ? "Preparing neural readout" : "Preparing measurement network";
    report(value,value === n || value === 2*n);
  });
  const next = measurementCursor({decoder,prefix});
  const inferenceMs = performance.now()-started;
  status = "";
  // Split shots by prefix, retaining log masses for very wide registers.
  // The explicit stack also handles widths beyond JavaScript's call stack.
  const rows = [], bits = Array(n), readBits = program.readBits || [];
  const mapped = readBits.length && (readBits.length !== n || readBits.some((q,i) => q !== i));
  const histogram = mapped ? new Map() : null;
  let outcomes = 0, mostFrequent = {bits:"",count:0,ties:0};
  function observe(word,count) {
    if (count > mostFrequent.count) mostFrequent = {bits:word,count,ties:1};
    else if (count === mostFrequent.count) {
      mostFrequent.ties++;
      if (word < mostFrequent.bits) mostFrequent.bits = word;
    }
  }
  function rank(a,b,key) {
    return b[key]-a[key] || (a.bits < b.bits ? -1 : a.bits > b.bits ? 1 : 0);
  }
  // Sort complete lists once. For a bounded display, keep just the best
  // finished observations as they arrive from the sampling workers.
  function retain(list,row,key) {
    if (!limited) {
      list.push(row);
      return;
    }
    let lo = 0, hi = list.length;
    while (lo < hi) {
      const mid = Math.floor((lo+hi)/2);
      if (rank(list[mid],row,key) < 0) lo = mid+1;
      else hi = mid;
    }
    if (lo < maxRows) {
      list.splice(lo,0,row);
      if (list.length > maxRows) list.pop();
    }
  }
  // Each split resolves one more bit for every shot sharing this prefix.
  // Count those decisions separately from complete bitstrings at the leaves.
  samplingBit = 1;
  begin("sampling",shots*n);
  function record(word,count,logP) {
    const row = {bits:word, p:Math.exp(logP), logP, count};
    if (histogram) row.classical = readBits.map(q => word[q]).join("");
    if (count) {
      outcomes++;
      if (histogram) histogram.set(row.classical,(histogram.get(row.classical) || 0)+count);
      else observe(row.bits,count);
    }
    if (enumerate || count) retain(rows,row,"logP");
    completedShots += count;
    states = outcomes;
    if ((states & 255) === 0) report(done);
  }
  // Keep small batches local when worker initialization dominates.
  const parallel = schedule && !enumerate && shots > 1 && n*shots >= 8192;
  const batchedLocal = !parallel && !enumerate && shots > 1 && n*shots >= 512;
  function* traverse() {
    const stack = [{i:0, count:shots, logP:0}];
    while (stack.length) {
      const {i, count, logP, bit} = stack.pop();
      if (i) bits[wire[i-1]] = bit;
      if (i === n) {
        record(bits.join(""),count,logP);
        continue;
      }
      // Send only independent tails that cost more than rebuilding their
      // prefix. Everything else continues on the shared traversal.
      if ((parallel || batchedLocal) && count === 1 && i*2 < n) {
        yield {start:bits.slice(0,i).join(""),seed,logP};
        seed = (seed+Math.imul(n-i,0x6D2B79F5)) >>> 0;
        continue;
      }
      const {p,one} = next(i,bits,bit);
      samplingBit = i+1;
      const zeros = splitShots(count,p,one);
      done += count;
      if (count && (i & 63) === 0) report(done);
      if (enumerate || count > zeros) {
        stack.push({i:i+1,bit:1,count:count-zeros,logP:logP+(p < one ? Math.log1p(-p) : Math.log(one))});
      }
      if (enumerate || zeros) stack.push({i:i+1,bit:0,count:zeros,logP:logP+(one < p ? Math.log1p(-one) : Math.log(p))});
    }
  }
  const iterator = traverse();
  if (parallel) {
    return schedule({decoder,prefix,wire},iterator,({bits,logP,decisions}) => {
      done += decisions;
      record(bits,1,logP);
      report(done);
    }).then(finish);
  }
  if (batchedLocal) {
    const complete = continueShots({decoder,prefix,wire});
    for (;;) {
      const jobs = [];
      for (let k = 0; k < 16; k++) {
        const item = iterator.next();
        if (item.done) break;
        jobs.push(item.value);
      }
      if (!jobs.length) break;
      for (const {bits,logP,decisions} of complete(jobs)) {
        done += decisions;
        record(bits,1,logP);
        report(done);
      }
    }
    return finish();
  }
  iterator.next();
  return finish();

  function finish() {
    report(total,true);
    begin("results",rows.length);
    let measurements = null;
    if (histogram) {
      measurements = [];
      for (const [bits,count] of histogram) {
        observe(bits,count);
        retain(measurements,{bits,count},"count");
      }
    }
    if (enumerate) rows.sort((a,b) => a.bits < b.bits ? -1 : 1);
    else if (!limited) {
      rows.sort((a,b) => rank(a,b,"logP"));
      measurements?.sort((a,b) => rank(a,b,"count"));
    }
    // Results progress follows basis rows even when several of them map
    // to the same classical word.
    let otherShots = shots;
    for (const row of rows) {
      otherShots -= row.count;
      if ((++done & 255) === 0) report(done);
    }
    report(done,true);
    return {rows, measurements, measurementOutcomes:histogram?.size, mostFrequent,
            bloch, shots, outcomes, otherShots, mode, inferenceMs, projected, amplitudes,
            distribution:{decoder,wire,readBits,prefix},
            complete:enumerate, runtime:performance.now()-started};
  }
}

// Any basis word can be scored from the same neural pass, even if no shot
// visited its prefix. Use strings for indices so widths above 53 work too.
function predictWord({decoder,wire,readBits,prefix},bits,count = 0) {
  if (bits.length !== wire.length || /[^01]/.test(bits)) throw Error("Invalid basis word.");
  const next = measurementCursor({decoder,prefix});
  let logP = 0;
  for (let i = 0; i < wire.length; i++) {
    const {p,one} = next(i,bits,i && +bits[wire[i-1]]);
    logP += bits[wire[i]] === "1" ? (p < one ? Math.log1p(-p) : Math.log(one)) :
      (one < p ? Math.log1p(-one) : Math.log(p));
  }
  const classical = readBits.length ? readBits.map(q => bits[q]).join("") : bits;
  return {bits,count,p:Math.exp(logP),logP,classical};
}


// All shots use the same projected overlap matrices. Keep one copy per
// worker and reuse its two-lane scratch vector across the neural batch.
function projectionKernel(decoder) {
  if (!acceleratedPrefix.module || !decoder.some(row => row.psi)) return;
  const wasm = new WebAssembly.Instance(acceleratedPrefix.module,{math:{exp:Math.exp}}).exports;
  const start = wasm.__heap_base.value;
  const offsets = new Array(decoder.length);
  let offset = start, size = 0;
  for (const [i,row] of decoder.entries()) if (row.psi) {
    offsets[i] = offset;
    offset += row.effect.byteLength;
    size = Math.max(size,row.psi.length);
  }
  const end = offset+8*size;
  if (end > 2**32) return;
  const pages = Math.ceil((end-wasm.memory.buffer.byteLength)/65536);
  if (pages > 0) {
    try { wasm.memory.grow(pages); }
    catch (error) { if (error instanceof RangeError) return; throw error; }
  }
  const data = new Float64Array(wasm.memory.buffer);
  for (const [i,row] of decoder.entries()) if (row.psi) data.set(row.effect,offsets[i]/8);
  const vector = new Float64Array(wasm.memory.buffer,offset,size);
  return (i,v) => {
    vector.set(v);
    wasm.masses(offset,v.length,offsets[i]);
    return vector;
  };
}

function measurementCursor({decoder,prefix},batched = false,masses) {
  const step = !batched && prefix && prefixDecoder(prefix);
  if (!batched && prefix) masses = projectionKernel(decoder);
  const paths = new Array(decoder.length);
  let maxLen = 0;
  for (let i = 0; i < decoder.length; i++) {
    if (decoder[i].psi && decoder[i].psi.length > maxLen) maxLen = decoder[i].psi.length;
  }
  const scratch = new Float64Array(maxLen);
  return function next(i,bits,previous) {
    const row = decoder[i], prev = row.previous;
    if (row.base) return row.base;
    const {weights,psi,effect:g} = row;
    const len = psi.length, v = scratch.subarray(0,len);
    if (prev !== undefined) {
      const parent = paths[prev], before = decoder[prev].psi;
      const child = paths[i] ??= new Float64Array(weights.length);
      let largest = 0;
      for (let a = 0, b = 2*(+bits[prev]); a < parent.length; a += 2, b += 4) {
        const re = parent[a]*before[b]-parent[a+1]*before[b+1];
        const im = parent[a]*before[b+1]+parent[a+1]*before[b];
        child[a] = re;
        child[a+1] = im;
        const mag2 = re*re+im*im;
        if (mag2 > largest) largest = mag2;
      }
      const scale = largest > 0 ? Math.sqrt(largest) : 1;
      for (let a = 0; a < child.length; a++) child[a] /= scale;
    } else paths[i] = weights;
    const L = paths[i];
    for (let a = 0, b = 0; a < L.length; a += 2, b += 4) {
      const re = L[a], im = L[a+1];
      v[b] = re*psi[b]-im*psi[b+1];
      v[b+1] = re*psi[b+1]+im*psi[b];
      v[b+2] = re*psi[b+2]-im*psi[b+3];
      v[b+3] = re*psi[b+3]+im*psi[b+2];
    }
    let zero = 0, one = 0, diagZero = 0, diagOne = 0;
    if (masses && len > 16) {
      for (let a = 0, t = 0; a < len; a += 4) {
        const diag = g[t];
        diagZero += diag*(v[a]*v[a]+v[a+1]*v[a+1]);
        diagOne += diag*(v[a+2]*v[a+2]+v[a+3]*v[a+3]);
        t += (len-a) >> 1;
      }
      const norm = masses(i,v);
      zero = norm[0];
      one = norm[1];
    } else {
      // Evaluate both quadratic forms. Each Hermitian conjugate pair
      // contributes twice its real part.
      let t = 0;
      for (let a = 0; a < len; a += 4) {
        const ar = v[a], ai = v[a+1], br = v[a+2], bi = v[a+3];
        const dz = g[t]*(ar*ar+ai*ai), do1 = g[t]*(br*br+bi*bi);
        diagZero += dz;
        diagOne += do1;
        zero += dz;
        one += do1;
        t += 2;
        let z = 0, o = 0;
        for (let b = a+4; b < len; b += 4) {
          const r = g[t++], s = g[t++];
          z += r*(ar*v[b]+ai*v[b+1])-s*(ar*v[b+1]-ai*v[b]);
          o += r*(br*v[b+2]+bi*v[b+3])-s*(br*v[b+3]-bi*v[b+2]);
        }
        zero += 2*z;
        one += 2*o;
      }
    }
    zero = zero > 1e-14*diagZero ? zero : 0;
    one = one > 1e-14*diagOne ? one : 0;
    const sum = zero+one;
    if (!Number.isFinite(sum)) throw Error("Non-finite neural measurement.");
    // A zero-mass prefix can only occur in an indexed or exhaustive check.
    // Its descendants already carry log mass -Infinity.
    const p = sum ? zero/sum : .5, q = sum ? one/sum : .5;
    return batched ? {p,one:q} : readoutBit(row.neural,p,q,step(i,previous,p,q));
  };
}

// Avoid printing zero for a finite probability outside the floating-point
// exponent range. Keep the natural logarithm as the native prediction.
function decimalPrediction(logValue) {
  if (logValue === -Infinity) return "0";
  if (logValue >= Math.log(2**-1022)) return String(Math.exp(logValue));
  const exponent = Math.floor(logValue/Math.LN10);
  return Math.exp(logValue-exponent*Math.LN10)+"e"+exponent;
}

// A prefix with a single shot has exactly one continuation. Every bit
// reserves one Mulberry32 draw, so worker order cannot change the seed.
function continueShots({decoder,prefix,wire}) {
  const batch = prefix && acceleratedPrefix(prefix,4);
  const masses = batch && projectionKernel(decoder);
  const states = Array.from({length:batch ? 4 : 1}, () => ({
    bits:new Array(wire.length), valid:0, measure:measurementCursor({decoder,prefix},!!batch,masses)
  }));
  const logs = new Float64Array(8);
  return jobs => {
    const rows = [];
    for (let first = 0; first < jobs.length; first += states.length) {
      const count = Math.min(jobs.length-first,states.length);
      let common = wire.length;
      for (let b=0; b<count; b++) {
        const s = states[b], job = jobs[first+b];
        const limit = Math.min(s.valid,job.start.length);
        let match = 0;
        while (match < limit && s.bits[wire[match]] === +job.start[match]) match++;
        if (match < common) common = match;
        s.start = job.start; s.seed = job.seed; s.logP = job.logP;
      }
      for (let b=count; b<states.length; b++) states[b].valid = 0;
      for (let i = common; i < wire.length; i++) {
        let previous = 0;
        for (let b=0; b<count; b++) {
          const s = states[b], prev = i && s.bits[wire[i-1]];
          const {p,one} = s.measure(i,s.bits,prev);
          s.p = p; s.one = one;
          if (batch) {
            previous |= prev << b;
            logs[2*b] = Math.log(p || Number.MIN_VALUE);
            logs[2*b+1] = Math.log(one || Number.MIN_VALUE);
          }
        }
        const odds = batch && batch(i,previous,logs);
        for (let b=0; b<count; b++) {
          const s = states[b];
          if (i < s.start.length) {
            s.bits[wire[i]] = +s.start[i];
            continue;
          }
          const {p,one} = batch ? readoutBit(decoder[i].neural,s.p,s.one,odds[b]) : s;
          s.seed = (s.seed+0x6D2B79F5) >>> 0;
          const bit = singleBit(s.seed,p,one);
          s.bits[wire[i]] = bit;
          s.logP += bit ? (p < one ? Math.log1p(-p) : Math.log(one)) :
            (one < p ? Math.log1p(-one) : Math.log(p));
        }
      }
      for (let b=0; b<count; b++) {
        const s = states[b];
        s.valid = wire.length;
        rows.push({bits:s.bits.join(""),logP:s.logP,decisions:wire.length-s.start.length});
      }
    }
    return rows;
  };
}

function sampleRandom(seed) {
  let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
  return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
}

function singleBit(seed,zero,one) {
  const minority = sampleRandom(seed) < Math.min(zero,one)/(zero+one);
  return +(minority !== (zero <= one));
}

// Dispatch work lazily. Each helper owns its causal cache. Completed
// results are merged immediately, without a second list of all outcomes.
async function parallelShots(context,iterator,accept) {
  const threads = navigator.hardwareConcurrency || 1;
  const pool = [];
  // A worker opened from file:// has an opaque origin. It must create
  // its own child URL so that nested workers can also run offline.
  const source = [gelu,readoutBit,prefixKernel,acceleratedPrefix,prefixDecoder,projectionKernel,measurementCursor,
    sampleRandom,singleBit,continueShots].map(fn => fn.toString()).join("\n");
  const url = URL.createObjectURL(new Blob([source, `
    let complete;
    onmessage = ({data}) => {
      try {
        if (data.context) complete = continueShots(data.context);
        else postMessage(complete(data.jobs));
      } catch (error) { postMessage({error:error.message}); }
    };`],{type:"text/javascript"}));
  let local;
  function take() {
    const jobs = [];
    for (let i = 0; i < 16; i++) {
      const item = iterator.next();
      if (item.done) break;
      jobs.push(item.value);
    }
    return jobs;
  }
  async function lane(batch) {
    let helper;
    try {
      helper = new Worker(url);
      pool.push(helper);
      helper.postMessage({context});
    } catch {
      helper = null;
    }
    while (batch.length) {
      let completed;
      if (helper) {
        try {
          completed = await new Promise((resolve,reject) => {
            helper.onmessage = ({data}) => data.error ? reject(Error(data.error)) : resolve(data);
            helper.onerror = e => { e.preventDefault(); reject(Error(e.message)); };
            helper.postMessage({jobs:batch});
          });
        } catch {
          helper.terminate();
          helper = null;
        }
      }
      if (!helper) completed = (local ??= continueShots(context))(batch);
      for (const row of completed) accept(row);
      batch = take();
    }
  }
  try {
    const pending = [];
    for (let i = 0; i < threads; i++) {
      const batch = take();
      if (!batch.length) break;
      pending.push(lane(batch));
    }
    await Promise.all(pending);
  } finally {
    for (const helper of pool) helper.terminate();
    URL.revokeObjectURL(url);
  }
}
