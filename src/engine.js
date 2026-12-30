// Circuit execution is independent of the UI and of the Python training project.
function simulate(model, program, {shots = 4096, seed = 42, mode = "learned", readout = "auto"}, onProgress) {
  const started = performance.now();
  const {n} = program;
  const ops = program.ops;
  const enumerate = readout === "all";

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
  const {bloch,wire,decoder} = model.forward(n,batch,mode,(fraction,label) => {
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
  const inferenceMs = performance.now()-started;
  status = "";
  // Split shots by prefix, retaining log masses for very wide registers.
  // The explicit stack also handles widths beyond JavaScript's call stack.
  const rows = [], bits = Array(n);
  let outcomes = 0;
  // Each split resolves one more bit for every shot sharing this prefix.
  // Count those decisions separately from complete bitstrings at the leaves.
  samplingBit = 1;
  begin("sampling",shots*n);
  const stack = [{i:0, count:shots, logP:0}];
  while (stack.length) {
    const {i, count, logP, bit, parity = 1} = stack.pop();
    if (i) bits[wire[i-1]] = bit;
    if (i === n) {
      rows.push({bits:bits.join(""), p:Math.exp(logP), logP, count});
      if (count) outcomes++;
      completedShots += count;
      states = rows.length;
      if ((states & 255) === 0) report(done);
      continue;
    }
    const sign = decoder[i].first ? 1 : parity;
    const {p,one} = conditionalProbabilities(decoder[i],bits,sign);
    samplingBit = i+1;
    const zeros = splitShots(count,p,one);
    done += count;
    if (count && (i & 63) === 0) report(done);
    if (enumerate || count > zeros) {
      stack.push({i:i+1,bit:1,parity:-sign,count:count-zeros,logP:logP+(p < one ? Math.log1p(-p) : Math.log(one))});
    }
    if (enumerate || zeros) stack.push({i:i+1,bit:0,parity:sign,count:zeros,logP:logP+(one < p ? Math.log1p(-one) : Math.log(p))});
  }
  report(total,true);
  begin("results",rows.length);
  if (enumerate) rows.sort((a,b) => a.bits < b.bits ? -1 : 1);
  // Retain every predicted basis row and aggregate its assigned bits.
  const readBits = program.readBits || [];
  let measurements = null;
  if (readBits.length && (readBits.length !== n || readBits.some((q,i) => q !== i))) {
    const histogram = new Map();
    for (const row of rows) {
      row.classical = readBits.map(q => row.bits[q]).join("");
      if (row.count) histogram.set(row.classical,(histogram.get(row.classical) || 0) + row.count);
      if ((++done & 255) === 0) report(done);
    }
    measurements = Array.from(histogram, ([bits,count]) => ({bits,count,p:count/shots}));
  }
  report(total,true);
  return {rows, measurements, bloch, shots, outcomes, mode, inferenceMs,
          distribution:{decoder,wire,readBits},
          complete:enumerate, runtime:performance.now()-started};
}

// Any basis word can be scored from the same neural pass, even if no shot
// visited its prefix. Use strings for indices so widths above 53 work too.
function predictWord({decoder,wire,readBits},bits,count = 0) {
  if (bits.length !== wire.length || /[^01]/.test(bits)) throw Error("Invalid basis word.");
  let logP = 0, sign = 1;
  for (let i = 0; i < wire.length; i++) {
    if (decoder[i].first) sign = 1;
    const {p,one} = conditionalProbabilities(decoder[i],bits,sign);
    if (+bits[wire[i]]) sign = -sign;
    logP += bits[wire[i]] === "1" ? (p < one ? Math.log1p(-p) : Math.log(one)) :
      (one < p ? Math.log1p(-one) : Math.log(p));
  }
  const classical = readBits.length ? readBits.map(q => bits[q]).join("") : bits;
  return {bits,count,p:Math.exp(logP),logP,classical};
}


function conditionalProbabilities({base,inputs,neural,z,joint,parity},bits,prefixSign) {
  if (base) return base;
  let p = 0, one = 0;
  if (joint) {
    const {parents,even,odd} = joint;
    let signs = 0;
    for (let i = 0; i < parents.length; i++) signs += (+bits[parents[i]])*2**i;
    for (let i = 0; i < even.length; i++) {
      let sign = 1;
      for (let mask = i&signs; mask; mask &= mask-1) sign = -sign;
      p += sign*(even[i]+odd[i]);
      one += sign*(even[i]-odd[i]);
    }
    p = Math.max(0,p);
    one = Math.max(0,one);
  } else {
    for (const {parent,weight,covariance,parentZ} of inputs) {
      const sign = +bits[parent] ? -1 : 1;
      const conditional = z+covariance/(sign+parentZ);
      const mean = conditional/Math.max(1,Math.abs(conditional));
      p += weight*(1+mean);
      one += weight*(1-mean);
    }
  }
  if (!p && !one) { p = 1+z; one = 1-z; }
  const sum = p+one;
  // A prefix parity can constrain the next wire even when all its
  // pair correlations vanish. Use its centered response only for the
  // uncertainty left by the local prediction.
  if (parity && p && one && Math.abs(parity.prefix) < 1) {
    const covariance = parity.signal-z*parity.prefix;
    const shift = 2*(p/sum)*(one/sum)*covariance/(prefixSign+parity.prefix);
    const zero = Math.max(0,p/sum+shift), other = Math.max(0,one/sum-shift);
    return readoutBit(neural,zero/(zero+other),other/(zero+other));
  }
  return readoutBit(neural,p/sum,one/sum);
}

// Avoid printing zero for a finite probability outside the floating-point
// exponent range. Keep the natural logarithm as the native prediction.
function decimalPrediction(logValue) {
  if (logValue === -Infinity) return "0";
  if (logValue >= Math.log(2**-1022)) return String(Math.exp(logValue));
  const exponent = Math.floor(logValue/Math.LN10);
  return Math.exp(logValue-exponent*Math.LN10)+"e"+exponent;
}
