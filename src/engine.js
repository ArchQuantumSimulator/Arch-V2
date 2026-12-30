// Circuit execution is independent of the UI and of the Python training project.
function simulate(model, program, {shots = 4096, seed = 42, mode = "learned", readout = "auto"}, onProgress) {
  const started = performance.now();
  const {n} = program;
  const ops = program.ops;
  // Full enumeration is used by the independent statevector benchmark.
  // The app only ranks finished observations, never partial prefixes.
  const enumerate = readout === "all";
  const displayCount = 32;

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
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  }

  // Draw an exact binomial split. Geometric gaps skip long deterministic
  // stretches without dropping the low-probability branch.
  function splitShots(count, zero, one) {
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
  const {bloch,wire,decoder,prefix} = model.forward(n,batch,mode,(fraction,label) => {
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
    else if (count === mostFrequent.count) mostFrequent.ties++;
  }
  // Each completed word is visited once with its entire shot count.
  // Log probabilities preserve ordering below the floating-point range.
  function retain(list,row,key) {
    let lo = 0, hi = list.length;
    while (lo < hi) {
      const mid = Math.floor((lo+hi)/2), other = list[mid];
      if (other[key] > row[key] || (other[key] === row[key] && other.bits < row.bits)) lo = mid+1;
      else hi = mid;
    }
    if (lo < displayCount) {
      list.splice(lo,0,row);
      if (list.length > displayCount) list.pop();
    }
  }
  // Each split resolves one more bit for every shot sharing this prefix.
  // Count those decisions separately from complete bitstrings at the leaves.
  samplingBit = 1;
  begin("sampling",shots*n);
  const stack = [{i:0, count:shots, logP:0}];
  while (stack.length) {
    const {i, count, logP, bit} = stack.pop();
    if (i) bits[wire[i-1]] = bit;
    if (i === n) {
      const row = {bits:bits.join(""), p:Math.exp(logP), logP, count};
      if (histogram) row.classical = readBits.map(q => bits[q]).join("");
      if (count) {
        outcomes++;
        if (histogram) histogram.set(row.classical,(histogram.get(row.classical) || 0)+count);
        else observe(row.bits,count);
      }
      if (enumerate) rows.push(row);
      else if (count) retain(rows,row,"logP");
      completedShots += count;
      states = outcomes;
      if ((states & 255) === 0) report(done);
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
  report(total,true);
  begin("results",histogram?.size ?? rows.length);
  if (enumerate) rows.sort((a,b) => a.bits < b.bits ? -1 : 1);
  let measurements = null;
  if (histogram) {
    measurements = [];
    for (const [bits,count] of histogram) {
      observe(bits,count);
      if (enumerate) measurements.push({bits,count});
      else retain(measurements,{bits,count},"count");
      if ((++done & 255) === 0) report(done);
    }
  }
  const otherShots = shots-rows.reduce((sum,row) => sum+row.count,0);
  report(total,true);
  return {rows, measurements, measurementOutcomes:histogram?.size, mostFrequent,
          bloch, shots, outcomes, otherShots, mode, inferenceMs,
          distribution:{decoder,wire,readBits,prefix},
          complete:enumerate, runtime:performance.now()-started};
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


// Both learned heads receive the same prior for a given prefix. Keep both
// sides of each conditional split until the sampler assigns the shots.
function measurementCursor({decoder,prefix}) {
  const step = prefix && prefixDecoder(prefix), signs = new Float64Array(decoder.length);
  const bound = v => v/Math.max(1,Math.abs(v));
  return function next(i,bits,previous) {
    const {base,inputs,neural,z,terms,history,transverse} = decoder[i];
    if (base) return base;
    const {prior,previous:before,signal} = history;
    const sign = signs[i] = prior === undefined ? 1 : signs[prior]*(+bits[prior] ? -1 : 1);
    let mean = 0;
    for (const {parent,weight,covariance,parentZ} of inputs) {
      const bit = +bits[parent] ? -1 : 1;
      mean += weight*bound(z+covariance/(bit+parentZ));
    }
    if (!inputs.length) mean = z;
    // Resolve the feedback corrections using the two actual outcomes of
    // each contributing gate. Both parents can be anywhere in the prefix.
    let sum=0, total=0;
    for (const {a,b,za,zb,ab,ac,bc,abc,confidence} of terms) {
      const s = +bits[a] ? -1 : 1, t = +bits[b] ? -1 : 1;
      const mass = 1+s*za+t*zb+s*t*ab;
      if (mass>0) {
        sum+=confidence*bound((z+s*ac+t*bc+s*t*abc)/mass);
        total+=confidence;
      }
    }
    // The prefix sign adds a signal even when each pair on its own
    // carries no information. Do not count a known parent twice.
    if (prior !== undefined && decoder[prior].history.prior !== undefined &&
        Math.abs(before)<1) {
      const shift = (1-mean*mean)*(signal-z*before)/(sign+before);
      mean = bound(mean+shift);
    }
    const norm = Math.max(1,total);
    mean = bound((sum+(norm-total)*mean)/norm);
    const minority = Math.max((1-Math.abs(mean))/2,prior === undefined ? transverse : 0);
    const p = mean < 0 ? minority : 1-minority;
    const one = mean < 0 ? 1-minority : minority;
    return readoutBit(neural,p,one,step(i,previous,p,one));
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
