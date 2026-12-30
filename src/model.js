// Gaussian CDF via an erf approximation, absolute error below 1.5e-7.
function gelu(x) {
  const z = Math.abs(x) * Math.SQRT1_2, t = 1 / (1 + 0.3275911 * z);
  const p = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t;
  return x * 0.5 * (1 + Math.sign(x) * (1 - p * Math.exp(-z*z)));
}

// Evaluate the native measurement MLP for this prefix. Only its last
// two inputs (conditional log probabilities) change with the shot bits.
function readoutBit({head,mean,sumSquares,projection},p,one,causalOdds = 0) {
  if (!Number.isFinite(p+one)) throw Error("Invalid readout probabilities.");
  if (!p || !one) return {p,one};
  const logP = Math.log(p), logOne = Math.log(one);
  const left = logP-mean, right = logOne-mean;
  const {length,bias,w0,w1,output,offset,scale} = head;
  const shift = (left+right)/length;
  const inv = 1/Math.sqrt((sumSquares+left*left+right*right)/length-shift*shift+1e-5);
  let difference = offset;
  for (let i = 0; i < projection.length; i++) {
    const x = (projection[i]+w0[i]*left+w1[i]*right)*inv + bias[i];
    difference += output[i]*gelu(x);
  }
  const odds = logP-logOne+scale*difference+causalOdds;
  if (!Number.isFinite(odds)) throw Error("Non-finite neural prediction. Check weights and angles.");
  // Retain the minority probability even when the larger rounds to 1.
  const tail = Math.exp(-Math.abs(odds)), low = tail/(1+tail), high = 1/(1+tail);
  return odds < 0 ? {p:low,one:high} : {p:high,one:low};
}

// The SIMD implementation follows the checkpoint's float32 precision. Its
// scratch space is proportional to register width. No output rows live here.
function acceleratedPrefix(context,lanes = 1) {
  if (typeof WebAssembly === "undefined" || typeof prefixKernel !== "function") return;
  const {n,dim,width,attentionHeads,blocks,causalScale} = context;
  let wasm;
  try {
    if (!acceleratedPrefix.module) {
      const bytes = Uint8Array.from(atob(prefixKernel()),x => x.charCodeAt(0));
      acceleratedPrefix.module = new WebAssembly.Module(bytes);
    }
    wasm = new WebAssembly.Instance(acceleratedPrefix.module,{math:{exp:Math.exp}}).exports;
  } catch (error) {
    if (error instanceof WebAssembly.CompileError) return;
    throw error;
  }
  const start = wasm.__heap_base.value;
  const header = [n,dim,width,attentionHeads,blocks.length];
  const copies = [];
  let offset = start+4*(12+11*blocks.length);
  function reserve(size,...arrays) {
    header.push(offset);
    let at = offset/4;
    for (const data of arrays) {
      copies.push([data,at]);
      at += data.length;
    }
    offset += 4*size;
  }
  function vector(v) { reserve(v.length,v); }
  function normalization({weight,bias}) { reserve(weight.length+bias.length,weight,bias); }
  function linear({weight,bias},tile = true) {
    const count = bias.length, cols = weight.length/count;
    const packed = weight.slice();
    if (tile) for (let i = 0, at = 0; i+16 <= count; i += 16) {
      for (let c = 0; c < cols; c++) {
        for (let j = 0; j < 16; j++) packed[at++] = weight[(i+j)*cols+c];
      }
    }
    reserve(bias.length+weight.length,bias,packed);
  }
  vector(context.base);
  vector(context.bos);
  vector(context.bitEmb);
  linear(context.input,false);
  normalization(context.norm);
  linear(context.head);
  reserve(lanes*(6*dim+width)+Math.max(n,lanes));
  for (const b of blocks) {
    normalization(b.ln1);
    linear(b.qkv);
    linear(b.proj);
    normalization(b.ln_cross);
    linear(b.cq);
    linear(b.cproj);
    normalization(b.ln2);
    linear(b.fc1);
    linear(b.fc2);
    vector(b.cross);
    reserve(lanes*2*dim*n);
  }
  // If the wasm heap cannot address the arrays, use the same JS equations.
  if (offset > 2**32) return;
  const pages = Math.ceil((offset-wasm.memory.buffer.byteLength)/65536);
  if (pages > 0) {
    try { wasm.memory.grow(pages); }
    catch (error) { if (error instanceof RangeError) return; throw error; }
  }
  new Uint32Array(wasm.memory.buffer,start,header.length).set(header);
  const data = new Float32Array(wasm.memory.buffer);
  for (const [values,at] of copies) data.set(values,at);
  if (lanes === 4) {
    const odds = new Float64Array(lanes);
    return (i,previous,logs) => {
      const ptr = wasm.batch(start,i,previous,logs[0],logs[1],logs[2],logs[3],logs[4],logs[5],logs[6],logs[7])/4;
      for (let b = 0; b < lanes; b++) odds[b] = causalScale*data[ptr+b];
      return odds;
    };
  }
  return (i,previous,p,one) => causalScale*wasm.step(start,i,previous,
    Math.log(p || Number.MIN_VALUE),Math.log(one || Number.MIN_VALUE));
}

// One cursor per depth-first traversal. On a sibling visit the suffix is
// overwritten from that depth. Everything before it is the shared prefix.
function prefixDecoder(context) {
  const accelerated = acceleratedPrefix(context);
  if (accelerated) return accelerated;
  const {n,dim,width,attentionHeads,base,bos,bitEmb,causalScale,blocks,input,norm,head} = context;
  const span = dim/attentionHeads, scale = 1/Math.sqrt(span);
  const {exp,sqrt,log} = Math;
  const cache = blocks.map(() => new Float64Array(2*dim*n));
  const scores = new Float64Array(n), x = new Float64Array(dim);
  const normalized = new Float64Array(dim), qkv = new Float64Array(3*dim);
  const hidden = new Float64Array(width), mixed = new Float64Array(dim);

  function normalize({weight,bias}) {
    let sum = 0, variance = 0;
    for (let j = 0; j < dim; j++) sum += x[j];
    const mean = sum/dim;
    for (let j = 0; j < dim; j++) variance += (x[j]-mean)**2;
    const inv = 1/sqrt(variance/dim+1e-5);
    for (let j = 0; j < dim; j++) normalized[j] = (x[j]-mean)*inv*weight[j]+bias[j];
  }

  function linear({weight,bias},src,out,residual = false) {
    const length = src.length;
    for (let i = 0, k = 0; i < bias.length; i++) {
      let v = bias[i], j = 0;
      for (; j+3 < length; j += 4, k += 4) {
        v += weight[k]*src[j]+weight[k+1]*src[j+1]+weight[k+2]*src[j+2]+weight[k+3]*src[j+3];
      }
      for (; j < length; j++) v += weight[k++]*src[j];
      out[i] = residual ? out[i]+v : v;
    }
  }

  // Interleaved K,V rows. Every head includes the entire active range.
  function attend(kv,count) {
    mixed.fill(0);
    for (let start = 0; start < dim; start += span) {
      const end = start+span;
      let max = -Infinity, sum = 0;
      for (let r = 0, at = 0; r < count; r++, at += 2*dim) {
        let dot = 0;
        for (let j = start; j < end; j++) dot += qkv[j]*kv[at+j];
        scores[r] = dot*scale;
        if (scores[r] > max) max = scores[r];
      }
      for (let r = 0, at = dim; r < count; r++, at += 2*dim) {
        const v = exp(scores[r]-max);
        sum += v;
        for (let j = start; j < end; j++) mixed[j] += v*kv[at+j];
      }
      for (let j = start; j < end; j++) mixed[j] /= sum;
    }
  }

  // log(0) cannot enter a linear layer. Only an exact zero needs a
  // finite embedding. Its actual mass stays zero in the measurement head.
  return function step(i,previous,p,one) {
    const l = log(p || Number.MIN_VALUE), r = log(one || Number.MIN_VALUE);
    for (let j = 0; j < dim; j++) {
      const token = i ? bitEmb[previous*dim+j] : bos[j];
      x[j] = base[i*dim+j]+token+input.bias[j]+input.weight[2*j]*l+input.weight[2*j+1]*r;
    }
    for (let b = 0; b < blocks.length; b++) {
      const block = blocks[b], kv = cache[b];
      normalize(block.ln1);
      linear(block.qkv,normalized,qkv);
      kv.set(qkv.subarray(dim),i*2*dim);
      attend(kv,i+1);
      linear(block.proj,mixed,x,true);
      normalize(block.ln_cross);
      linear(block.cq,normalized,qkv);
      attend(block.cross,n);
      linear(block.cproj,mixed,x,true);
      normalize(block.ln2);
      linear(block.fc1,normalized,hidden);
      for (let j = 0; j < width; j++) hidden[j] = gelu(hidden[j]);
      linear(block.fc2,hidden,x,true);
    }
    normalize(norm);
    linear(head,normalized,qkv);
    return causalScale*(qkv[0]-qkv[1]);
  };
}

// The page and its Blob worker share this predictor and the readout above.
function createModel(pack) {
  const singles = "ID H X Y Z S SDG T TDG SX SXDG RX RY RZ P U".split(" ");
  const pairs = "CX CY CZ CH SWAP ISWAP CP CRX CRY CRZ RZZ RXX RYY".split(" ");
  const {frequencies: K, width, dim, network, attentionHeads, mixers, readoutBlocks, components} = pack || {};
  const features = 6 * K + 7;
  const integer = n => Number.isSafeInteger(n) && n >= 0;
  if (pack?.format !== "arch-v2-neural-4" || !network || !integer(components) || !components ||
      !integer(readoutBlocks) || !readoutBlocks ||
      !integer(mixers) || !mixers || !integer(attentionHeads) || !attentionHeads || dim % attentionHeads ||
      !integer(dim) || !dim || dim % 8 ||
      !integer(K) || !integer(width) || width < 1 ||
      typeof pack.label !== "string" || !pack.label.trim() || pack.label.length > 120 ||
      !integer(pack.step) || !integer(pack.epoch) || !Array.isArray(pack.heads) || pack.heads.length !== 2) {
    throw Error("Neural readout needs the projection heads and causal decoder. Re-export the .pt file with export_weights.py.");
  }

  let parameters = 0;
  function unpack(data, n) {
    if (typeof data !== "string" || data.length !== 4 * Math.ceil(4*n/3)) throw Error("Invalid tensor length.");
    const raw = atob(data);
    if (raw.length !== 4*n) throw Error("Truncated weight tensor.");
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = raw.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const values = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      values[i] = view.getFloat32(4*i, true);
      if (!Number.isFinite(values[i])) throw Error("Non-finite network weight.");
    }
    parameters += n;
    return values;
  }
  const names = singles.concat(pairs);
  const lookup = new Map(names.map((name, row) => [name,row]));
  const heads = pack.heads.map((head, k) => {
    const size = k ? 32 : 8;
    if (!Array.isArray(head?.gates) || JSON.stringify(head.gates) !== JSON.stringify(names)) {
      throw Error("Gate catalog or token order does not match Arch V2.");
    }
    return {
      size,
      basis: unpack(head.basis, names.length * features * size),
      bias: unpack(head.bias, names.length * width),
      angle: unpack(head.angle, width * features),
      output: unpack(head.output, size * width),
      offset: unpack(head.offset, size),
    };
  });
  const token = unpack(network.tokens,names.length*dim);
  const initial = unpack(network.ket0_state,dim);
  const posScale = Math.tanh(unpack(network.pos_scale,1)[0]);
  const scale = Math.tanh(unpack(network.neural_readout_scale,1)[0]);
  const obsScale = Math.tanh(unpack(network.obs_residual_scale,1)[0]);
  const causalScale = Math.tanh(unpack(network.causal_readout_scale,1)[0]);
  const bos = unpack(network.bit_bos,dim);
  const bitEmb = unpack(network["bit_emb.weight"],2*dim);
  const layers = {};
  function layer(name,rows,cols = 1) {
    layers[name] = {weight:unpack(network[name]?.weight,rows*cols), bias:unpack(network[name]?.bias,rows)};
  }
  for (const spec of [
    ["gate_enc.0",width,dim+features+40], ["gate_enc.2",dim,width], ["gate_enc.3",dim],
    ["ln_h",dim], ["mat_1q",64,dim], ["mat_2q",256,dim],
    ["op_1q.0",width,3*dim], ["op_1q.2",2*dim,width],
    ["op_2q.0",width,5*dim], ["op_2q.2",4*dim,width],
    ["ln_spinor",dim],
    ["spinor_head.0",width,dim], ["spinor_head.2",4*components,width],
    ["branch_w_head.0",width,dim], ["branch_w_head.2",2*components,width],
    ["readout_mlp.0",dim+2], ["readout_mlp.1",width,dim+2], ["readout_mlp.3",2,width],
    ["branch_in_proj",dim,2], ["readout_norm",dim], ["readout_head",2,dim],
    ["obs_head.0",dim+4], ["obs_head.1",width,dim+4], ["obs_head.3",8,width],
    ["edge_bias_proj",attentionHeads,dim],
  ]) layer(...spec);
  for (let i = 0; i < mixers; i++) {
    const key = "final_mixers."+i+".";
    layer(key+"ln1",dim);
    layer(key+"ln2",dim);
    layer(key+"qkv",3*dim,dim);
    layer(key+"proj",dim,dim);
    layer(key+"fc1",width,dim);
    layer(key+"fc2",dim,width);
  }
  for (let i = 0; i < readoutBlocks; i++) {
    const key = "readout_blocks."+i+".";
    for (const name of ["ln1","ln_s","ln_cross","ln2"]) layer(key+name,dim);
    layer(key+"qkv",3*dim,dim);
    layer(key+"proj",dim,dim);
    layer(key+"cq",dim,dim);
    layer(key+"ckv",2*dim,dim);
    layer(key+"cproj",dim,dim);
    layer(key+"fc1",width,dim);
    layer(key+"fc2",dim,width);
  }

  function encode([theta = 0, phi = 0, lambda = 0]) {
    const f = [];
    for (const a of [theta, phi, lambda]) {
      for (let k = 1; k <= K; k++) f.push(Math.sin(a * 0.5 * k));
      for (let k = 1; k <= K; k++) f.push(Math.cos(a * 0.5 * k));
    }
    const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
    f.push(1, c * Math.cos(phi + lambda), c * Math.sin(phi + lambda),
           s * Math.cos(phi), s * Math.sin(phi), s * Math.cos(lambda), s * Math.sin(lambda));
    return f;
  }

  function synthesize({basis, bias, angle, output, offset, size}, row, f) {
    const hidden = new Float64Array(width), matrix = new Float64Array(size);
    for (let i = 0; i < width; i++) {
      let v = bias[row * width + i];
      for (let j = 0; j < features; j++) v += f[j] * angle[i * features + j];
      hidden[i] = gelu(v);
    }
    for (let k = 0; k < size; k++) {
      let residual = offset[k];
      for (let i = 0; i < width; i++) residual += hidden[i] * output[k * width + i];
      let value = 0.1 * residual;
      for (let j = 0; j < features; j++) value += f[j] * basis[(row * features + j) * size + k];
      matrix[k] = value;
    }
    return matrix;
  }

  function predict(name, params = []) {
    const row = lookup.get(name);
    return synthesize(heads[+(row >= singles.length)],row,encode(params));
  }

  function linear(name, x, activate = false) {
    const {weight,bias} = layers[name], out = new Float64Array(bias.length);
    for (let i = 0, k = 0; i < out.length; i++) {
      let v = bias[i];
      for (let j = 0; j < x.length; j++) v += weight[k++]*x[j];
      out[i] = activate ? gelu(v) : v;
    }
    return out;
  }

  function norm(name,x) {
    const {weight,bias} = layers[name], y = new Float64Array(x.length);
    let mean = 0, variance = 0;
    for (let i = 0; i < x.length; i++) mean += x[i];
    mean /= x.length;
    for (let i = 0; i < x.length; i++) variance += (x[i]-mean)**2;
    const inv = 1/Math.sqrt(variance/x.length+1e-5);
    for (let i = 0; i < x.length; i++) y[i] = (x[i]-mean)*inv*weight[i]+bias[i];
    return y;
  }

  function concat(...arrays) {
    const out = new Float64Array(arrays.reduce((n,a) => n+a.length,0));
    let i = 0;
    for (const a of arrays) { out.set(a,i); i += a.length; }
    return out;
  }

  // The recurrent state is an N x dim matrix. Wires index its rows directly.
  function init(n) {
    const h = new Float64Array(n*dim);
    for (let j = 0; j < dim/2; j++) {
      const frequency = Math.exp(-2*j*Math.log(10000)/dim);
      for (let q = 0; q < n; q++) {
        const i = q*dim+2*j;
        h[i] = initial[2*j]+0.1*posScale*Math.sin(q*frequency);
        h[i+1] = initial[2*j+1]+0.1*posScale*Math.cos(q*frequency);
      }
    }
    return h;
  }

  // One dense layer for a batch of feature rows. Four rows share each
  // weight load. The tail is evaluated by the same scalar layer.
  function dense(name, xs, activate = false) {
    const {weight,bias} = layers[name], result = new Array(xs.length);
    const width = bias.length;
    let i = 0;
    for (; i+3 < xs.length; i += 4) {
      const a = xs[i], b = xs[i+1], c = xs[i+2], d = xs[i+3];
      const A = result[i] = new Float64Array(width), B = result[i+1] = new Float64Array(width);
      const C = result[i+2] = new Float64Array(width), D = result[i+3] = new Float64Array(width);
      for (let j = 0, k = 0; j < width; j++) {
        let u = bias[j], v = u, w = u, z = u;
        for (let t = 0; t < a.length; t++) {
          const x = weight[k++];
          u += a[t]*x; v += b[t]*x; w += c[t]*x; z += d[t]*x;
        }
        A[j] = activate ? gelu(u) : u;
        B[j] = activate ? gelu(v) : v;
        C[j] = activate ? gelu(w) : w;
        D[j] = activate ? gelu(z) : z;
      }
    }
    for (; i < xs.length; i++) result[i] = linear(name,xs[i],activate);
    return result;
  }

  // Embed the entire sequence. Repeated gate/angle tokens share rows
  // in the batch, including the two operator heads consumed by gate_enc.
  function encodeBatch(ops) {
    const lookupId = new Map(), tokens = [], groups = [[],[]];
    const ids = new Uint32Array(ops.length);
    for (let i = 0; i < ops.length; i++) {
      const {name,params} = ops[i], key = [name,...params].join("/");
      let id = lookupId.get(key);
      if (id === undefined) {
        const row = lookup.get(name);
        if (row === undefined) throw Error("Unknown network gate "+name);
        id = tokens.length;
        lookupId.set(key,id);
        const pair = row >= singles.length;
        groups[+pair].push(id);
        tokens.push({row,f:encode(params)});
      }
      ids[i] = id;
    }
    const batch = tokens.map(t => {
      const {row,f} = t;
      const u1 = synthesize(heads[0],row,f), u2 = synthesize(heads[1],row,f);
      t.operator = row >= singles.length ? u2 : u1;
      return concat(token.subarray(row*dim,(row+1)*dim),f,u1,u2);
    });
    const encoded = dense("gate_enc.2",dense("gate_enc.0",batch,true));
    for (const [pair,group] of groups.entries()) {
      const inputs = group.map(i => tokens[i].embedding = norm("gate_enc.3",encoded[i]));
      const matrices = dense(pair ? "mat_2q" : "mat_1q",inputs);
      group.forEach((id,i) => { tokens[id].matrix = matrices[i]; });
    }
    return {tokens,ids};
  }

  const sigmoid = x => 1/(1+Math.exp(-x));

  // The checkpoint's one-pass associative scan. Generate all affine maps
  // from the same initial register, batching by arity. Repeated incidences
  // of a token on the same wires share a row of the neural operator batch.
  function scan(n,ops,{tokens,ids},progress) {
    const h = init(n);
    const normalized = Array.from({length:n},(_,q) => norm("ln_h",h.subarray(q*dim,(q+1)*dim)));
    const groups = [[],[]], seen = new Map();
    const timeline = Array.from({length:n},() => []);
    for (let i = 0; i < ops.length; i++) {
      const qs = ops[i].qs, t = tokens[ids[i]];
      const key = ids[i]+"/"+qs.join("/");
      let row = seen.get(key);
      if (!row) {
        row = {qs,t};
        groups[qs.length-1].push(row);
        seen.set(key,row);
      }
      for (let j = 0; j < qs.length; j++) timeline[qs[j]].push({row,j});
    }
    progress(.24,"Mixing wire features");
    for (const [pair,group] of groups.entries()) {
      const size = pair ? 16 : 8, prefix = pair ? "op_2q." : "op_1q.";
      const input = group.map(row => {
        const {qs,t} = row, source = qs.map(q => normalized[q]);
        const mixed = row.mixed = qs.map(() => new Float64Array(dim));
        for (let offset = 0; offset < dim; offset += 8) {
          for (let i = 0; i < size; i++) {
            const x = source[i>>3][offset+(i&7)];
            for (let j = 0; j < size; j++) mixed[j>>3][offset+(j&7)] += x*t.matrix[i*size+j];
          }
        }
        return concat(...source,...mixed,t.embedding);
      });
      const hidden = dense(prefix+"0",input,true);
      progress(pair ? .59 : .33,"Evaluating neural operators");
      const output = dense(prefix+"2",hidden);
      for (let i = 0; i < group.length; i++) group[i].output = output[i];
      progress(pair ? .70 : .45,"Evaluating neural operators");
    }
    // Reduce each wire independently in circuit order. Identity updates
    // on uninvolved wires never need to be materialized.
    const half = dim/2;
    for (let q = 0; q < n; q++) {
      for (const {row,j} of timeline[q]) {
        const output = row.output, delta = 2*j*dim, mask = delta+dim, mixed = row.mixed[j];
        for (let k = 0; k < half; k++) {
          const a = output[mask+k], b = output[mask+k+half];
          const r = sigmoid(a+2), angle = Math.PI*Math.tanh(b);
          const re = r*Math.cos(angle), im = r*Math.sin(angle);
          const p = q*dim+k, x = h[p], y = h[p+half];
          h[p] = re*x-im*y+0.25*(mixed[k]+sigmoid(a)*output[delta+k]);
          h[p+half] = re*y+im*x+0.25*(mixed[k+half]+sigmoid(b)*output[delta+k+half]);
        }
      }
    }
    return h;
  }

  // Full-register attention. Stream one query row at a time to avoid
  // allocating a separate n x n score matrix per attention head.
  function mix(h,ops,{tokens,ids},progress = () => {}) {
    const n = h.length/dim, size = dim/attentionHeads, factor = 1/Math.sqrt(size);
    const rows = Array.from({length:n},(_,i) => h.subarray(i*dim,(i+1)*dim));
    const bias = rows.map(() => new Map());
    const edge = dense("edge_bias_proj",tokens.map(t => t.embedding));
    for (let i = 0; i < ops.length; i++) {
      const [a,b] = ops[i].qs;
      if (b === undefined) continue;
      let v = bias[a].get(b);
      if (!v) {
        v = new Float64Array(attentionHeads);
        bias[a].set(b,v);
        bias[b].set(a,v);
      }
      for (let j = 0; j < attentionHeads; j++) v[j] += edge[ids[i]][j];
    }
    for (let q = 0; q < n; q++) {
      for (let j = 0; j < dim; j += 2) {
        const angle = q*Math.exp(-Math.log(10000)*j/dim);
        rows[q][j] += posScale*Math.sin(angle);
        rows[q][j+1] += posScale*Math.cos(angle);
      }
      for (const [r,v] of bias[q]) if (r > q) {
        for (let j = 0; j < attentionHeads; j++) v[j] = Math.tanh(v[j]*.5);
      }
    }
    const scores = new Float64Array(n), keys = new Float64Array(n*dim), values = new Float64Array(n*dim);
    function residual(delta) {
      for (let q = 0; q < n; q++) for (let j = 0; j < dim; j++) rows[q][j] += delta[q][j];
    }
    for (let layer = 0; layer < mixers; layer++) {
      const prefix = "final_mixers."+layer+".";
      const qkv = dense(prefix+"qkv",rows.map(r => norm(prefix+"ln1",r)));
      const outputs = rows.map(() => new Float64Array(dim));
      for (let q = 0; q < n; q++) {
        keys.set(qkv[q].subarray(dim,2*dim),q*dim);
        values.set(qkv[q].subarray(2*dim),q*dim);
      }
      for (let i = 0; i < n; i++) {
        if (!(i%64)) progress((layer+i/n)/mixers);
        const query = qkv[i], result = outputs[i];
        for (let head = 0; head < attentionHeads; head++) {
          const offset = head*size, end = offset+size;
          for (let q = 0; q < n; q++) {
            let v = 0;
            for (let j = offset, p = q*dim; j < end; j++) v += query[j]*keys[p+j];
            scores[q] = v*factor;
          }
          for (const [q,weight] of bias[i]) scores[q] += weight[head];
          let max = -Infinity, sum = 0;
          for (let q = 0; q < n; q++) max = Math.max(max,scores[q]);
          for (let q = 0; q < n; q++) {
            const w = Math.exp(scores[q]-max);
            sum += w;
            for (let j = offset, p = q*dim; j < end; j++) result[j] += values[p+j]*w;
          }
          for (let j = offset; j < end; j++) result[j] /= sum;
        }
      }
      residual(dense(prefix+"proj",outputs));
      residual(dense(prefix+"fc2",dense(prefix+"fc1",rows.map(r => norm(prefix+"ln2",r)),true)));
    }
    return h;
  }

  // The checkpoint was calibrated on X, Y, Z and nearest-neighbor ZZ
  // plus the complete, attention-mixed hidden register.
  function observables(h,b4) {
    const input = b4.map((v,q) => norm("obs_head.0",concat(h.subarray(q*dim,(q+1)*dim),v)));
    return dense("obs_head.3",dense("obs_head.1",input,true)).map(v => v.map(x => x*obsScale));
  }

  // Fold the fixed part of LayerNorm and the first linear layer into
  // per-wire projections. Center all inputs on the hidden row's mean.
  // This leaves two variable columns and one shared normalization factor.
  function prepareReadout(h) {
    const ln = layers["readout_mlp.0"], first = layers["readout_mlp.1"], last = layers["readout_mlp.3"];
    const length = dim+2, w0 = new Float64Array(width), w1 = new Float64Array(width);
    const output = new Float64Array(width), bias = linear("readout_mlp.1",ln.bias);
    for (let i = 0; i < width; i++) {
      const base = i*length;
      let sum = 0;
      for (let j = 0; j < length; j++) sum += first.weight[base+j]*ln.weight[j];
      w0[i] = first.weight[base+dim]*ln.weight[dim]-sum/length;
      w1[i] = first.weight[base+dim+1]*ln.weight[dim+1]-sum/length;
      output[i] = last.weight[i]-last.weight[width+i];
    }
    const head = {length,bias,w0,w1,output,offset:last.bias[0]-last.bias[1],scale};
    const rows = [];
    const centeredRows = Array.from({length:h.length/dim},(_,q) => {
      const x = new Float64Array(length);
      let mean = 0, sumSquares = 0;
      for (let j = 0; j < dim; j++) mean += h[q*dim+j];
      mean /= dim;
      for (let j = 0; j < dim; j++) {
        const centered = h[q*dim+j]-mean;
        x[j] = centered*ln.weight[j];
        sumSquares += centered*centered;
      }
      rows.push({head,mean,sumSquares});
      return x;
    });
    dense("readout_mlp.1",centeredRows).forEach((projection,q) => {
      // The shared bias above already includes this linear layer's bias.
      for (let i = 0; i < width; i++) projection[i] -= first.bias[i];
      rows[q].projection = projection;
    });
    return rows;
  }

  function readout(h,rows) {
    const prepared = prepareReadout(h);
    for (const row of rows) Object.assign(row,readoutBit(prepared[row.q],row.p,row.one ?? 1-row.p));
  }

  // Positions and all cross-attention keys/values depend only on the
  // completed circuit pass. Share them across shots and indexed queries.
  function preparePrefix(h) {
    const n = h.length/dim, base = h.slice(), blocks = [];
    for (let q = 0; q < n; q++) {
      for (let j = 0; j < dim; j += 2) {
        const angle = q*Math.exp(-Math.log(10000)*j/dim);
        base[q*dim+j] += Math.sin(angle);
        base[q*dim+j+1] += Math.cos(angle);
      }
    }
    for (let i = 0; i < readoutBlocks; i++) {
      const prefix = "readout_blocks."+i+".", block = {};
      const normalized = Array.from({length:n},(_,q) =>
        norm(prefix+"ln_s",h.subarray(q*dim,(q+1)*dim)));
      const cross = new Float64Array(2*h.length);
      dense(prefix+"ckv",normalized).forEach((row,q) => cross.set(row,2*q*dim));
      for (const name of ["ln1","qkv","proj","ln_cross","cq","cproj","ln2","fc1","fc2"]) {
        block[name] = layers[prefix+name];
      }
      blocks.push({...block,cross});
    }
    return {n,dim,width,attentionHeads,base,bos,bitEmb,causalScale,blocks,
      input:layers.branch_in_proj,norm:layers.readout_norm,head:layers.readout_head};
  }

  // Modified Gram-Schmidt with a second pass prevents norm drift even on long circuits.
  // Complex matrices are row-major, real block followed by imaginary block.
  function unitary(m) {
    const n = m.length / 2, d = Math.sqrt(n);
    for (let col = 0; col < d; col++) {
      for (let pass = 0; pass < 2; pass++) {
        for (let prev = 0; prev < col; prev++) {
          let re = 0, im = 0;
          for (let i = prev, j = col; j < n; i += d, j += d) {
            re += m[i]*m[j] + m[i+n]*m[j+n];
            im += m[i]*m[j+n] - m[i+n]*m[j];
          }
          for (let i = prev, j = col; j < n; i += d, j += d) {
            m[j] -= re*m[i] - im*m[i+n];
            m[j+n] -= im*m[i] + re*m[i+n];
          }
        }
      }
      let length = 0;
      for (let j = col; j < n; j += d) length += m[j]**2 + m[j+n]**2;
      if (!Number.isFinite(length) || length === 0) throw Error("Degenerate predicted gate. Check the weights and angles.");
      length = Math.sqrt(length);
      for (let j = col; j < n; j += d) {
        m[j] /= length;
        m[j+n] /= length;
      }
    }
    return m;
  }

  // project_readout_state in the training checkout. Complex numbers are
  // interleaved. Each wire emits both amplitudes for every model component.
  function projectReadout(h,progress = () => {}) {
    const n = h.length/dim;
    const features = Array.from({length:n},(_,q) => norm("ln_spinor",h.subarray(q*dim,(q+1)*dim)));
    const pooled = new Float64Array(dim);
    for (const row of features) for (let j = 0; j < dim; j++) pooled[j] += row[j]/n;
    const weights = linear("branch_w_head.2",linear("branch_w_head.0",pooled,true));
    const psi = dense("spinor_head.2",dense("spinor_head.0",features,true));
    function normalize(row,size) {
      for (let start = 0; start < row.length; start += size) {
        let sum = 0;
        for (let j = start; j < start+size; j++) sum += row[j]*row[j];
        if (!Number.isFinite(sum)) throw Error("Non-finite neural projection. Check weights and angles.");
        const norm = Math.max(1e-6,Math.sqrt(sum));
        for (let j = start; j < start+size; j++) row[j] /= norm;
      }
    }
    normalize(weights,weights.length);
    for (const row of psi) normalize(row,4);

    // G[q,m,k] = product over wires j > q of <psi[j,m] | psi[j,k]>.
    // The lower triangle is the conjugate of the upper triangle. Storing
    // each pair once preserves all cross terms, including their phases.
    const right = new Array(n);
    const size = components*(components+1);
    const last = right[n-1] = new Float64Array(size);
    for (let t = 0; t < size; t += 2) last[t] = 1;
    for (let q = n-1; q > 0; q--) {
      const v = psi[q], g = right[q], out = right[q-1] = new Float64Array(size);
      let t = 0;
      for (let a = 0; a < v.length; a += 4) {
        for (let b = a; b < v.length; b += 4) {
          const re = v[a]*v[b]+v[a+1]*v[b+1]+v[a+2]*v[b+2]+v[a+3]*v[b+3];
          const im = v[a]*v[b+1]-v[a+1]*v[b]+v[a+2]*v[b+3]-v[a+3]*v[b+2];
          out[t] = g[t]*re-g[t+1]*im;
          out[t+1] = g[t]*im+g[t+1]*re;
          t += 2;
        }
      }
      progress(n-q);
    }
    progress(n);
    return {psi,weights,right};
  }

  // The three one-wire observables from _branch_bloch_4. The measurement
  // decoder reads the projection directly and never uses this display data.
  function projectedBloch({psi,weights,right},progress) {
    const left = new Float64Array(right[0].length);
    let t = 0;
    for (let a = 0; a < weights.length; a += 2) {
      for (let b = a; b < weights.length; b += 2) {
        const pair = a === b ? 1 : 2;
        left[t++] = pair*(weights[a]*weights[b]+weights[a+1]*weights[b+1]);
        left[t++] = pair*(weights[a]*weights[b+1]-weights[a+1]*weights[b]);
      }
    }
    return psi.map((v,q) => {
      const g = right[q];
      let x = 0, y = 0, z = 0, mass = 0, t = 0;
      for (let a = 0; a < v.length; a += 4) {
        for (let b = a; b < v.length; b += 4) {
          const lr = left[t], li = left[t+1];
          const r = lr*g[t]-li*g[t+1], i = lr*g[t+1]+li*g[t];
          const r00 = v[a]*v[b]+v[a+1]*v[b+1], i00 = v[a]*v[b+1]-v[a+1]*v[b];
          const r11 = v[a+2]*v[b+2]+v[a+3]*v[b+3], i11 = v[a+2]*v[b+3]-v[a+3]*v[b+2];
          const r01 = v[a]*v[b+2]+v[a+1]*v[b+3], i01 = v[a]*v[b+3]-v[a+1]*v[b+2];
          const r10 = v[a+2]*v[b]+v[a+3]*v[b+1], i10 = v[a+2]*v[b+1]-v[a+3]*v[b];
          x += r*(r01+r10)-i*(i01+i10);
          y += r*(i01-i10)+i*(r01-r10);
          z += r*(r00-r11)-i*(i00-i11);
          mass += r*(r00+r11)-i*(i00+i11);
          left[t++] = lr*(r00+r11)-li*(i00+i11);
          left[t++] = lr*(i00+i11)+li*(r00+r11);
        }
      }
      progress(psi.length+q+1);
      return [x,y,z].map(value => Math.max(-1,Math.min(1,value/Math.max(1e-8,mass))));
    });
  }

  // Build the connected sets from the circuit. The neural scan and causal
  // decoder still span all wires, including disconnected sets.
  function registers(n,ops,batch,mode) {
    const parent = Array.from({length:n},(_,q) => q);
    function root(q) {
      while (parent[q] !== q) {
        parent[q] = parent[parent[q]];
        q = parent[q];
      }
      return q;
    }
    for (const {qs:[a,b]} of ops) if (b !== undefined) parent[root(b)] = root(a);
    const parts = new Map();
    for (let q = 0; q < n; q++) {
      const id = root(q);
      if (!parts.has(id)) parts.set(id,{wires:[],steps:[]});
      parts.get(id).wires.push(q);
    }
    ops.forEach(({qs},i) => {
      const token = batch.tokens[batch.ids[i]];
      const matrix = token.readout ??= mode === "raw" ? token.operator : unitary(token.operator.slice());
      parts.get(root(qs[0])).steps.push({qs,matrix});
    });
    return parts.values();
  }

  // The training adapter's coherent addition of paths with identical
  // outputs. The network emits the complex matrix for each operation.
  // A contiguous slice represents all amplitudes sharing the same prefix.
  // No prefix probability table or energy threshold is used.
  function learnedAmplitudes({wires,steps},rows,bloch,advance) {
    const stride = new Map(wires.map((q,i) => [q,2**(wires.length-i)]));
    const data = new Float64Array(2*2**wires.length);
    const v = new Float64Array(8);
    data[0] = 1;
    let done = 0;
    for (const {qs:[a,b],matrix:g} of steps) {
      const s = stride.get(a), t = stride.get(b);
      if (b === undefined) {
        for (let k = 0; k < data.length; k += 2*s) {
          for (let i = k; i < k+s; i += 2) {
            const j = i+s, x = data[i], y = data[i+1], z = data[j], w = data[j+1];
            data[i]   = g[0]*x-g[4]*y+g[1]*z-g[5]*w;
            data[i+1] = g[0]*y+g[4]*x+g[1]*w+g[5]*z;
            data[j]   = g[2]*x-g[6]*y+g[3]*z-g[7]*w;
            data[j+1] = g[2]*y+g[6]*x+g[3]*w+g[7]*z;
          }
        }
      } else {
        const lo = Math.min(s,t), hi = Math.max(s,t), offset = [0,t,s,s+t];
        for (let base = 0; base < data.length; base += 2*hi) {
          for (let k = base; k < base+hi; k += 2*lo) {
            for (let i = k; i < k+lo; i += 2) {
              for (let j = 0; j < 4; j++) {
                v[2*j] = data[i+offset[j]];
                v[2*j+1] = data[i+offset[j]+1];
              }
              for (let r = 0; r < 4; r++) {
                let x = 0, y = 0;
                for (let j = 0; j < 4; j++) {
                  const re = g[4*r+j], im = g[16+4*r+j];
                  x += re*v[2*j]-im*v[2*j+1];
                  y += re*v[2*j+1]+im*v[2*j];
                }
                data[i+offset[r]] = x;
                data[i+offset[r]+1] = y;
              }
            }
          }
        }
      }
      let mass = 0;
      for (let i = 0; i < data.length; i++) mass += data[i]*data[i];
      if (!(mass > 0) || !Number.isFinite(mass)) throw Error("Invalid learned operator output.");
      advance(++done/(steps.length+wires.length));
      const norm = 1/Math.sqrt(mass);
      for (let i = 0; i < data.length; i++) data[i] *= norm;
    }
    let previous;
    for (const q of wires) {
      const step = stride.get(q);
      let x = 0, y = 0, z = 0;
      for (let k = 0; k < data.length; k += 2*step) {
        for (let i = k; i < k+step; i += 2) {
          const a = data[i], b = data[i+1], c = data[i+step], d = data[i+step+1];
          x += a*c+b*d;
          y += a*d-b*c;
          z += a*a+b*b-c*c-d*d;
        }
      }
      bloch[q] = [2*x,2*y,z];
      advance(++done/(steps.length+wires.length));
      rows[q] = {data,step,previous};
      previous = q;
    }
  }

  // A gate sweep couples one wire at a time to a new wire. The carried
  // qubit may be either operand. Single-wire rotations before, between
  // and after interactions can be absorbed into the incident matrices.
  // A returning sweep acts on the same qubits in reverse order.
  function operatorSweep({wires,steps},rows,bloch) {
    const n = wires.length;
    const pairs = steps.filter(s => s.qs.length === 2);
    if (n < 2 || (pairs.length !== n-1 && pairs.length !== 2*(n-1))) return false;
    const back = pairs.length > n-1;
    const is = (s,a,b) => s.qs.includes(a) && s.qs.includes(b);
    const star = n > 2 && is(pairs[1],wires[0],wires[2]);
    if (back && star) return false;
    for (let i = 0; i < n-1; i++) {
      const a = wires[star ? 0 : i], b = wires[i+1];
      if (!is(pairs[i],a,b) || (back && !is(pairs[pairs.length-1-i],a,b))) return false;
    }
    // Complex matrices use adjacent real and imaginary values.
    function matrix(d) { return new Float64Array(2*d*d); }
    function identity(d) {
      const m = matrix(d);
      for (let i = 0; i < d; i++) m[2*(i*d+i)] = 1;
      return m;
    }
    function multiply(a,b,d) {
      const out = matrix(d);
      for (let r = 0; r < d; r++) for (let c = 0; c < d; c++) {
        const j = 2*(r*d+c);
        for (let k = 0; k < d; k++) {
          const u = 2*(r*d+k), v = 2*(k*d+c);
          out[j] += a[u]*b[v]-a[u+1]*b[v+1];
          out[j+1] += a[u]*b[v+1]+a[u+1]*b[v];
        }
      }
      return out;
    }
    function dagger(m,d) {
      const out = matrix(d);
      for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) {
        out[2*(a*d+b)] = m[2*(b*d+a)];
        out[2*(a*d+b)+1] = -m[2*(b*d+a)+1];
      }
      return out;
    }
    function lift(a,b) {
      const out = matrix(4);
      for (let i = 0; i < 16; i++) {
        const r = 2*((i>>3)*2+(i>>1&1)), s = 2*((i>>2&1)*2+(i&1));
        out[2*i] = a[r]*b[s]-a[r+1]*b[s+1];
        out[2*i+1] = a[r]*b[s+1]+a[r+1]*b[s];
      }
      return out;
    }
    function gate(g,swap = false) {
      const out = new Float64Array(g.length);
      for (let i = 0; i < g.length/2; i++) {
        const j = swap ? (i&5)*2+(i&10)/2 : i;
        out[2*i] = g[j];
        out[2*i+1] = g[g.length/2+j];
      }
      return out;
    }
    const id = identity(2), pending = new Map(wires.map(q => [q,id]));
    const order = new Map(wires.map((q,i) => [q,i]));
    const gates = [];
    for (const {qs:[u,v],matrix:g} of steps) {
      if (v === undefined) {
        pending.set(u,multiply(gate(g),pending.get(u),2));
        continue;
      }
      const swap = order.get(u)>order.get(v), a = swap ? v : u, b = swap ? u : v;
      gates.push(multiply(gate(g,swap),lift(pending.get(a),pending.get(b)),4));
      pending.set(u,id);
      pending.set(v,id);
    }
    // A local pair of linear maps gives both next amplitudes. For a
    // returning sweep, carry the complete two-by-two operator on the
    // shared wire. This retains the interference between both passes.
    const d = back || star ? 4 : 2;
    const maps = wires.map(() => [matrix(d),matrix(d)]);
    function copy(out,j,g,k) {
      out[2*j] = g[2*k];
      out[2*j+1] = g[2*k+1];
    }
    if (back) {
      for (let q = 0; q < n; q++) {
        const rotation = pending.get(wires[q]);
        const up = !q ? null : multiply(lift(id,rotation),gates[gates.length-q],4);
        const end = q === n-1;
        for (let a = 0; a < (end ? 1 : 4); a++) {
          const inside = end ? id : matrix(2);
          if (!end) inside[2*a] = 1;
          if (!q) {
            const top = multiply(rotation,inside,2);
            for (let bit = 0; bit < 2; bit++) copy(maps[q][bit],a*d,top,bit*2);
          } else {
            const crossing = multiply(multiply(up,lift(id,inside),4),gates[q-1],4);
            for (let bit = 0; bit < 2; bit++) for (let j = 0; j < 4; j++)
              copy(maps[q][bit],a*d+j,crossing,8*(j>>1)+2*(j&1)+4*bit);
          }
        }
      }
    } else if (star) {
      // Keep the final measurement of the control as a second index
      // while reading its targets in declared order.
      for (let bit = 0; bit < 2; bit++) maps[0][bit][2*d*bit] = 1;
      for (let q = 1; q < n; q++) {
        const end = q === n-1;
        const g = multiply(lift(end ? pending.get(wires[0]) : id,pending.get(wires[q])),gates[q-1],4);
        for (let bit = 0; bit < 2; bit++) for (let c = 0; c < 2; c++) {
          for (let r = 0; r < 2; r++) for (let final = 0; final < 2; final++) {
            if (end && final !== r) continue;
            copy(maps[q][bit],(end ? 0 : 2*r+final)*d+2*c+final,g,8*r+4*bit+2*c);
          }
        }
      }
    } else {
      for (let q = 0; q < n-1; q++) {
        const g = multiply(lift(pending.get(wires[q]),id),gates[q],4);
        for (let bit = 0; bit < 2; bit++) for (let c = 0; c < 2; c++) for (let r = 0; r < 2; r++)
          copy(maps[q][bit],r*d+c,g,8*bit+4*r+2*c);
      }
      for (let bit = 0; bit < 2; bit++) for (let c = 0; c < 2; c++)
        copy(maps[n-1][bit],c,pending.get(wires[n-1]),2*bit+c);
    }
    // Sum the squared norms of the continuations, retaining every
    // complex cross term. No basis strings are enumerated.
    function trace(a) {
      let sum = 0;
      for (let i = 0; i < d; i++) sum += a[2*i*(d+1)];
      return sum;
    }
    function add(a,b) {
      for (let i = 0; i < a.length; i++) a[i] += b[i];
      return a;
    }
    let effect = matrix(d);
    effect[0] = 1;
    for (let q = n-1; q >= 0; q--) {
      rows[wires[q]] = {maps:maps[q],effect,d,previous:wires[q-1]};
      const pair = maps[q].map(m => multiply(multiply(dagger(m,d),effect,d),m,d));
      effect = add(...pair);
    }
    let density = matrix(d);
    density[0] = 1;
    for (const q of wires) {
      const {maps,effect} = rows[q];
      const left = maps.map(m => multiply(m,density,d)), right = maps.map(m => dagger(m,d));
      const [zero,one] = left.map((m,j) => multiply(m,right[j],d));
      const cross = multiply(multiply(left[1],right[0],d),effect,d);
      const p = trace(multiply(zero,effect,d)), r = trace(multiply(one,effect,d));
      let im = 0;
      for (let i = 0; i < d; i++) im += cross[2*i*(d+1)+1];
      bloch[q] = [2*trace(cross)/(p+r),2*im/(p+r),(p-r)/(p+r)];
      density = add(zero,one);
    }
    return true;
  }

  function forward(n,ops,mode,progress = () => {},prepare = () => {}) {
    const batch = encodeBatch(ops);
    progress(.18,"Encoding circuit");
    const h = scan(n,ops,batch,progress);
    mix(h,ops,batch,f => progress(.72+.28*f,"Cross-wire attention"));
    progress(1,"Circuit encoded");
    prepare(0);
    const decoder = Array(n), bloch = Array(n);
    const wire = Array.from({length:n},(_,q) => q);
    let done = 0, projected = 0, amplitudes = 0;
    for (const part of registers(n,ops,batch,mode)) {
      const {wires} = part;
      if (!operatorSweep(part,decoder,bloch)) {
        // Compare the cost of retaining the full learned amplitude layer
        // with the work of the neural scan and decoder. Never allocate or
        // trim a partial layer. The projection itself uses all its outputs.
        const work = wires.length*dim*(mixers*(4*dim+2*width)+readoutBlocks*(8*dim+2*width));
        if (2**wires.length <= work) {
          learnedAmplitudes(part,decoder,bloch,f => prepare(done+wires.length*f));
          amplitudes += wires.length;
        } else {
          const local = new Float64Array(wires.length*dim);
          wires.forEach((q,i) => local.set(h.subarray(q*dim,(q+1)*dim),i*dim));
          projected += wires.length;
          const state = projectReadout(local,value => prepare(done+value));
          const estimates = projectedBloch(state,() => {});
          wires.forEach((q,i) => {
            decoder[q] = {psi:state.psi[i],weights:state.weights,effect:state.right[i],previous:wires[i-1]};
            bloch[q] = estimates[i];
          });
        }
      }
      done += wires.length;
      prepare(done);
    }
    const prefix = preparePrefix(h);
    prepareReadout(h).forEach((neural,q) => { decoder[q].neural = neural; });
    prepare(2*n);
    return {bloch,wire,decoder,prefix,projected,amplitudes};
  }

  // Independent ideal operators only for the import diagnostic.
  function reference(name, [a = 0, b = 0, l = 0] = []) {
    const c = Math.cos(a/2), s = Math.sin(a/2), h = Math.SQRT1_2;
    switch (name) {
      case "ID": return [1,0,0,1, 0,0,0,0];
      case "X": return [0,1,1,0, 0,0,0,0];
      case "Y": return [0,0,0,0, 0,-1,1,0];
      case "Z": return [1,0,0,-1, 0,0,0,0];
      case "H": return [h,h,h,-h, 0,0,0,0];
      case "S": case "SDG": return [1,0,0,0, 0,0,0,name === "S" ? 1 : -1];
      case "T": case "TDG": return [1,0,0,h, 0,0,0,name === "T" ? h : -h];
      case "SX": case "SXDG": {
        const t = name === "SX" ? 0.5 : -0.5;
        return [.5,.5,.5,.5, t,-t,-t,t];
      }
      case "RX": return [c,0,0,c, 0,-s,-s,0];
      case "RY": return [c,-s,s,c, 0,0,0,0];
      case "RZ": return [c,0,0,c, -s,0,0,s];
      case "P": return [1,0,0,Math.cos(a), 0,0,0,Math.sin(a)];
      case "U": return [c,-s*Math.cos(l),s*Math.cos(b),c*Math.cos(b+l),
                         0,-s*Math.sin(l),s*Math.sin(b),c*Math.sin(b+l)];
    }
    const m = new Float64Array(32);
    if (name.startsWith("C")) {
      const u = reference(name.slice(1), [a]);
      m[0] = m[5] = 1;
      for (let i = 0; i < 4; i++) {
        const j = 10 + 4 * (i >> 1) + (i & 1);
        m[j] = u[i];
        m[j+16] = u[i+4];
      }
    } else if (name === "ISWAP" || name === "SWAP") {
      const block = name === "SWAP" ? 0 : 16;
      m[0] = m[15] = m[block+6] = m[block+9] = 1;
    } else {
      for (let i = 0; i < 4; i++) {
        m[i*5] = c;
        const j = name === "RZZ" ? i : 3-i;
        const sign = (name === "RYY" && (i === 0 || i === 3)) ||
                     (name === "RZZ" && (i === 1 || i === 2));
        m[16 + 4*i + j] = sign ? s : -s;
      }
    }
    return m;
  }

  function validate() {
    let sum = 0, count = 0;
    for (const name of lookup.keys()) {
      const varying = /^(C?R|C?P|U)/.test(name);
      for (const value of varying ? [-2.5, -0.8, 0, 0.37, 1.61, Math.PI] : [0]) {
        const args = name === "U" ? [value, 0.2-value, 1.2+value/2] : [value];
        const pred = predict(name, args), target = reference(name, args);
        for (let i = 0; i < pred.length; i++) sum += (pred[i]-target[i])**2;
        count += pred.length;
        unitary(pred);
      }
    }
    const ops = [{name:"H",params:[],qs:[0]},{name:"CX",params:[],qs:[0,1]}];
    forward(2,ops);
    return {rmse: Math.sqrt(sum/count), parameters};
  }

  return {predict, unitary, reference, validate, encodeBatch, scan, mix, observables, readout, preparePrefix, projectReadout, forward};
}
