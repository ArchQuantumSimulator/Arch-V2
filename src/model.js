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
// When WebAssembly is unavailable and lanes === 4, fall back to a 4-lane
// weight-sharing JS batch kernel with identical causal equations.
function acceleratedPrefix(context,lanes = 1) {
  const {n,dim,width,attentionHeads,blocks,causalScale} = context;
  function jsBatch4() {
    const L = 4, span = dim/attentionHeads, scale = 1/Math.sqrt(span);
    const {exp,sqrt} = Math;
    const cache = blocks.map(() => Array.from({length:L}, () => new Float64Array(2*dim*n)));
    const xs = Array.from({length:L}, () => new Float64Array(dim));
    const norms = Array.from({length:L}, () => new Float64Array(dim));
    const qkvs = Array.from({length:L}, () => new Float64Array(3*dim));
    const hids = Array.from({length:L}, () => new Float64Array(width));
    const mixs = Array.from({length:L}, () => new Float64Array(dim));
    const scores = new Float64Array(n), odds = new Float64Array(L);
    const {base,bos,bitEmb,input,norm,head} = context;

    function normalize4({weight,bias}) {
      for (let b = 0; b < L; b++) {
        const x = xs[b], y = norms[b];
        let sum = 0, variance = 0;
        for (let j = 0; j < dim; j++) sum += x[j];
        const mean = sum/dim;
        for (let j = 0; j < dim; j++) { const d = x[j]-mean; variance += d*d; }
        const inv = 1/sqrt(variance/dim+1e-5);
        for (let j = 0; j < dim; j++) y[j] = (x[j]-mean)*inv*weight[j]+bias[j];
      }
    }

    function linear4({weight,bias},srcs,outs,residual = false) {
      const s0 = srcs[0], s1 = srcs[1], s2 = srcs[2], s3 = srcs[3];
      const o0 = outs[0], o1 = outs[1], o2 = outs[2], o3 = outs[3];
      const length = s0.length, rows = bias.length;
      for (let i = 0, k = 0; i < rows; i++) {
        let v0 = bias[i], v1 = v0, v2 = v0, v3 = v0;
        for (let j = 0; j < length; j++) {
          const w = weight[k++];
          v0 += w*s0[j]; v1 += w*s1[j]; v2 += w*s2[j]; v3 += w*s3[j];
        }
        if (residual) {
          o0[i] += v0; o1[i] += v1; o2[i] += v2; o3[i] += v3;
        } else {
          o0[i] = v0; o1[i] = v1; o2[i] = v2; o3[i] = v3;
        }
      }
    }

    function attend1(qkv,kv,count,mixed) {
      mixed.fill(0);
      for (let start = 0; start < dim; start += span) {
        const end = start+span;
        let max = -Infinity, sum = 0;
        for (let r = 0, at = 0; r < count; r++, at += 2*dim) {
          let dot = 0, j = start;
          for (; j+3 < end; j += 4) {
            dot += qkv[j]*kv[at+j] + qkv[j+1]*kv[at+j+1] + qkv[j+2]*kv[at+j+2] + qkv[j+3]*kv[at+j+3];
          }
          for (; j < end; j++) dot += qkv[j]*kv[at+j];
          const sc = dot*scale;
          scores[r] = sc;
          if (sc > max) max = sc;
        }
        for (let r = 0, at = dim; r < count; r++, at += 2*dim) {
          const v = exp(scores[r]-max);
          sum += v;
          let j = start;
          for (; j+3 < end; j += 4) {
            mixed[j] += v*kv[at+j]; mixed[j+1] += v*kv[at+j+1];
            mixed[j+2] += v*kv[at+j+2]; mixed[j+3] += v*kv[at+j+3];
          }
          for (; j < end; j++) mixed[j] += v*kv[at+j];
        }
        const inv = 1/sum;
        for (let j = start; j < end; j++) mixed[j] *= inv;
      }
    }

    return (i,previous,logs) => {
      const baseOff = i*dim;
      for (let b = 0; b < L; b++) {
        const x = xs[b], l = logs[2*b], r = logs[2*b+1];
        const bit = (previous >> b) & 1, tokOff = bit*dim;
        for (let j = 0; j < dim; j++) {
          const token = i ? bitEmb[tokOff+j] : bos[j];
          x[j] = base[baseOff+j]+token+input.bias[j]+input.weight[2*j]*l+input.weight[2*j+1]*r;
        }
      }
      for (let blk = 0; blk < blocks.length; blk++) {
        const block = blocks[blk], kvLanes = cache[blk];
        normalize4(block.ln1);
        linear4(block.qkv,norms,qkvs);
        for (let b = 0; b < L; b++) {
          const kv = kvLanes[b], qkv = qkvs[b];
          kv.set(qkv.subarray(dim),i*2*dim);
          attend1(qkv,kv,i+1,mixs[b]);
        }
        linear4(block.proj,mixs,xs,true);
        normalize4(block.ln_cross);
        linear4(block.cq,norms,qkvs);
        for (let b = 0; b < L; b++) attend1(qkvs[b],block.cross,n,mixs[b]);
        linear4(block.cproj,mixs,xs,true);
        normalize4(block.ln2);
        linear4(block.fc1,norms,hids);
        for (let b = 0; b < L; b++) {
          const hid = hids[b];
          for (let j = 0; j < width; j++) hid[j] = gelu(hid[j]);
        }
        linear4(block.fc2,hids,xs,true);
      }
      normalize4(norm);
      linear4(head,norms,qkvs);
      for (let b = 0; b < L; b++) odds[b] = causalScale*(qkvs[b][0]-qkvs[b][1]);
      return odds;
    };
  }
  if (typeof WebAssembly === "undefined" || typeof prefixKernel !== "function") {
    return lanes === 4 ? jsBatch4() : undefined;
  }
  let wasm;
  try {
    if (!acceleratedPrefix.module) {
      const bytes = Uint8Array.from(atob(prefixKernel()),x => x.charCodeAt(0));
      acceleratedPrefix.module = new WebAssembly.Module(bytes);
    }
    wasm = new WebAssembly.Instance(acceleratedPrefix.module,{math:{exp:Math.exp}}).exports;
  } catch (error) {
    if (error instanceof WebAssembly.CompileError) return lanes === 4 ? jsBatch4() : undefined;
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
  if (offset > 2**32) return lanes === 4 ? jsBatch4() : undefined;
  const pages = Math.ceil((offset-wasm.memory.buffer.byteLength)/65536);
  if (pages > 0) {
    try { wasm.memory.grow(pages); }
    catch (error) { if (error instanceof RangeError) return lanes === 4 ? jsBatch4() : undefined; throw error; }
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
        let dot = 0, j = start;
        for (; j+3 < end; j += 4) {
          dot += qkv[j]*kv[at+j] + qkv[j+1]*kv[at+j+1] + qkv[j+2]*kv[at+j+2] + qkv[j+3]*kv[at+j+3];
        }
        for (; j < end; j++) dot += qkv[j]*kv[at+j];
        scores[r] = dot*scale;
        if (scores[r] > max) max = scores[r];
      }
      for (let r = 0, at = dim; r < count; r++, at += 2*dim) {
        const v = exp(scores[r]-max);
        sum += v;
        let j = start;
        for (; j+3 < end; j += 4) {
          mixed[j] += v*kv[at+j]; mixed[j+1] += v*kv[at+j+1];
          mixed[j+2] += v*kv[at+j+2]; mixed[j+3] += v*kv[at+j+3];
        }
        for (; j < end; j++) mixed[j] += v*kv[at+j];
      }
      const inv = 1/sum;
      for (let j = start; j < end; j++) mixed[j] *= inv;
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
    const posFreq = Float64Array.from({length:dim/2},(_,j) => Math.exp(-Math.log(10000)*(2*j)/dim));
    for (let q = 0; q < n; q++) {
      for (let j = 0; j < dim/2; j++) {
        const angle = q*posFreq[j];
        rows[q][2*j] += posScale*Math.sin(angle);
        rows[q][2*j+1] += posScale*Math.cos(angle);
      }
      for (const [r,v] of bias[q]) if (r > q) {
        for (let j = 0; j < attentionHeads; j++) v[j] = Math.tanh(v[j]*.5);
      }
    }
    const scores = new Float64Array(n), headKeys = new Float64Array(n*size), headValues = new Float64Array(n*size);
    function residual(delta) {
      for (let q = 0; q < n; q++) for (let j = 0; j < dim; j++) rows[q][j] += delta[q][j];
    }
    for (let layer = 0; layer < mixers; layer++) {
      const prefix = "final_mixers."+layer+".";
      const qkv = dense(prefix+"qkv",rows.map(r => norm(prefix+"ln1",r)));
      const outputs = rows.map(() => new Float64Array(dim));
      for (let head = 0; head < attentionHeads; head++) {
        const offset = head*size;
        for (let q = 0; q < n; q++) {
          const row = qkv[q], base = q*size;
          for (let k = 0; k < size; k++) {
            headKeys[base+k] = row[dim+offset+k];
            headValues[base+k] = row[2*dim+offset+k];
          }
        }
        for (let i = 0; i < n; i++) {
          if (!head && !(i%64)) progress((layer+i/n)/mixers);
          const query = qkv[i], result = outputs[i], rowBias = bias[i];
          for (let q = 0, p = 0; q < n; q++, p += size) {
            let v = 0, k = 0;
            for (; k+3 < size; k += 4) {
              v += query[offset+k]*headKeys[p+k] + query[offset+k+1]*headKeys[p+k+1] +
                   query[offset+k+2]*headKeys[p+k+2] + query[offset+k+3]*headKeys[p+k+3];
            }
            for (; k < size; k++) v += query[offset+k]*headKeys[p+k];
            scores[q] = v*factor;
          }
          for (const [q,weight] of rowBias) scores[q] += weight[head];
          let max = -Infinity, sum = 0;
          for (let q = 0; q < n; q++) if (scores[q] > max) max = scores[q];
          for (let q = 0, p = 0; q < n; q++, p += size) {
            const w = Math.exp(scores[q]-max);
            sum += w;
            let k = 0;
            for (; k+3 < size; k += 4) {
              result[offset+k] += headValues[p+k]*w;
              result[offset+k+1] += headValues[p+k+1]*w;
              result[offset+k+2] += headValues[p+k+2]*w;
              result[offset+k+3] += headValues[p+k+3]*w;
            }
            for (; k < size; k++) result[offset+k] += headValues[p+k]*w;
          }
          const inv = 1/sum;
          for (let k = 0; k < size; k++) result[offset+k] *= inv;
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
    const posFreq = Float64Array.from({length:dim/2},(_,j) => Math.exp(-Math.log(10000)*(2*j)/dim));
    for (let q = 0; q < n; q++) {
      for (let j = 0; j < dim/2; j++) {
        const angle = q*posFreq[j];
        base[q*dim+2*j] += Math.sin(angle);
        base[q*dim+2*j+1] += Math.cos(angle);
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

  // G[q,m,k] = product over wires j > q of <psi[j,m] | psi[j,k]>.
  // The lower triangle is the conjugate of the upper triangle. Storing
  // each pair once preserves all cross terms, including their phases.
  function buildRight(psi,progress = () => {}) {
    const n = psi.length, active = psi[0].length/4;
    const right = new Array(n), size = active*(active+1);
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
    return right;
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
    const right = buildRight(psi,progress);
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

  // Closed-form 2x2 complex SVD: M_ij = s1 * u1_i * v1_j + z * u2_i * v2_j
  // with unit-norm u1, v1, u2, v2 and s1 >= |z| >= 0.
  function svd2x2(m00r,m00i,m01r,m01i,m10r,m10i,m11r,m11i) {
    const a = m00r*m00r+m00i*m00i+m10r*m10r+m10i*m10i;
    const b = m01r*m01r+m01i*m01i+m11r*m11r+m11i*m11i;
    if (!(a+b > 0)) {
      return {s1:0,zr:0,zi:0,
        u10r:1,u10i:0,u11r:0,u11i:0, v10r:1,v10i:0,v11r:0,v11i:0,
        u20r:0,u20i:0,u21r:1,u21i:0, v20r:0,v20i:0,v21r:1,v21i:0};
    }
    const hr = m00r*m01r+m00i*m01i+m10r*m11r+m10i*m11i;
    const hi = m00r*m01i-m00i*m01r+m10r*m11i-m10i*m11r;
    const hAbs = Math.hypot(hr,hi);
    let w10r,w10i,w11r,w11i;
    if (hAbs === 0) {
      if (a >= b) { w10r = 1; w10i = 0; w11r = 0; w11i = 0; }
      else { w10r = 0; w10i = 0; w11r = 1; w11i = 0; }
    } else {
      const d = 0.5*(a-b), rad = Math.hypot(d,hAbs);
      if (d >= 0) {
        const top = rad+d, inv = 1/Math.hypot(top,hAbs);
        w10r = top*inv; w10i = 0; w11r = hr*inv; w11i = -hi*inv;
      } else {
        const bot = rad-d, inv = 1/Math.hypot(hAbs,bot);
        w10r = hr*inv; w10i = hi*inv; w11r = bot*inv; w11i = 0;
      }
    }
    const w20r = -w11r, w20i = w11i, w21r = w10r, w21i = -w10i;
    let u10r = m00r*w10r-m00i*w10i+m01r*w11r-m01i*w11i;
    let u10i = m00r*w10i+m00i*w10r+m01r*w11i+m01i*w11r;
    let u11r = m10r*w10r-m10i*w10i+m11r*w11r-m11i*w11i;
    let u11i = m10r*w10i+m10i*w10r+m11r*w11i+m11i*w11r;
    const s1 = Math.hypot(u10r,u10i,u11r,u11i);
    if (s1 > 0) { u10r /= s1; u10i /= s1; u11r /= s1; u11i /= s1; }
    else { u10r = 1; u10i = 0; u11r = 0; u11i = 0; }
    const u20r = -u11r, u20i = u11i, u21r = u10r, u21i = -u10i;
    const t0r = m00r*w20r-m00i*w20i+m01r*w21r-m01i*w21i;
    const t0i = m00r*w20i+m00i*w20r+m01r*w21i+m01i*w21r;
    const t1r = m10r*w20r-m10i*w20i+m11r*w21r-m11i*w21i;
    const t1i = m10r*w20i+m10i*w20r+m11r*w21i+m11i*w21r;
    const zr = u20r*t0r+u20i*t0i+u21r*t1r+u21i*t1i;
    const zi = u20r*t0i-u20i*t0r+u21r*t1i-u21i*t1r;
    return {
      s1, zr, zi,
      u10r, u10i, u11r, u11i, v10r:w10r, v10i:-w10i, v11r:w11r, v11i:-w11i,
      u20r, u20i, u21r, u21i, v20r:w20r, v20i:-w20i, v21r:w21r, v21i:-w21i,
    };
  }

  // Coherent bounded-rank neural spinor projection for every circuit width.
  // All gate transformations come strictly from the synthesized neural heads,
  // outputting {psi, weights, right} directly for the projection decoder.
  function projectSpinors({wires,steps},advance) {
    const m = wires.length;
    if (m === 1) {
      let a0r = 1, a0i = 0, a1r = 0, a1i = 0;
      for (const {matrix:g} of steps) {
        const n0r = g[0]*a0r-g[4]*a0i+g[1]*a1r-g[5]*a1i;
        const n0i = g[0]*a0i+g[4]*a0r+g[1]*a1i+g[5]*a1r;
        const n1r = g[2]*a0r-g[6]*a0i+g[3]*a1r-g[7]*a1i;
        const n1i = g[2]*a0i+g[6]*a0r+g[3]*a1i+g[7]*a1r;
        const norm = Math.hypot(n0r,n0i,n1r,n1i);
        if (!(norm > 0) || !Number.isFinite(norm)) throw Error("Invalid learned operator output.");
        a0r = n0r/norm; a0i = n0i/norm; a1r = n1r/norm; a1i = n1i/norm;
      }
      advance(1);
      return {
        psi:[new Float64Array([a0r,a0i,a1r,a1i])],
        weights:new Float64Array([1,0]),
        right:[new Float64Array([1,0])],
        truncated:false,
      };
    }

    if (m <= 16 && (1 << m) <= components) {
      const stride = new Map(wires.map((q,i) => [q,1 << (m-i)]));
      const data = new Float64Array(2*(1 << m));
      const v = new Float64Array(8);
      data[0] = 1;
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
        const norm = 1/Math.sqrt(mass);
        for (let i = 0; i < data.length; i++) data[i] *= norm;
      }
      const s0 = 1 << m, s1 = 1 << (m-1), tails = 1 << (m-2);
      const terms = [];
      for (let tail = 0; tail < tails; tail++) {
        const base = 2*tail;
        const svd = svd2x2(
          data[base],data[base+1],
          data[base+s1],data[base+s1+1],
          data[base+s0],data[base+s0+1],
          data[base+s0+s1],data[base+s0+s1+1],
        );
        if (svd.s1 > 0) {
          terms.push({wr:svd.s1,wi:0,tail,
            u0r:svd.u10r,u0i:svd.u10i,u1r:svd.u11r,u1i:svd.u11i,
            v0r:svd.v10r,v0i:svd.v10i,v1r:svd.v11r,v1i:svd.v11i});
        }
        if (svd.zr !== 0 || svd.zi !== 0) {
          terms.push({wr:svd.zr,wi:svd.zi,tail,
            u0r:svd.u20r,u0i:svd.u20i,u1r:svd.u21r,u1i:svd.u21i,
            v0r:svd.v20r,v0i:svd.v20i,v1r:svd.v21r,v1i:svd.v21i});
        }
      }
      if (!terms.length) terms.push({wr:1,wi:0,tail:0,u0r:1,u0i:0,u1r:0,u1i:0,v0r:1,v0i:0,v1r:0,v1i:0});
      const R = terms.length;
      const weights = new Float64Array(2*R);
      const psi = Array.from({length:m}, () => new Float64Array(4*R));
      for (let r = 0; r < R; r++) {
        const t = terms[r];
        weights[2*r] = t.wr;
        weights[2*r+1] = t.wi;
        psi[0][4*r] = t.u0r; psi[0][4*r+1] = t.u0i; psi[0][4*r+2] = t.u1r; psi[0][4*r+3] = t.u1i;
        psi[1][4*r] = t.v0r; psi[1][4*r+1] = t.v0i; psi[1][4*r+2] = t.v1r; psi[1][4*r+3] = t.v1i;
        for (let k = 2; k < m; k++) {
          const bit = (t.tail >> (m-1-k)) & 1;
          psi[k][4*r + 2*bit] = 1;
        }
      }
      const right = buildRight(psi,advance);
      return {psi,weights,right,truncated:false};
    }

    const cap = components;
    const wireIdx = new Map(wires.map((q,i) => [q,i]));
    let spinors = new Float64Array(m*cap*4), nextSpinors = new Float64Array(m*cap*4);
    const w = new Float64Array(2*cap);
    let R = 1, truncated = false;
    w[0] = 1;
    for (let i = 0; i < m; i++) spinors[i*cap*4] = 1;
    const phi = new Float64Array(8), mapped = new Float64Array(8);
    const splits = new Array(cap);

    for (const {qs:[a,b],matrix:g} of steps) {
      if (b === undefined) {
        const ia = wireIdx.get(a), base = ia*cap*4;
        let maxW = 0;
        for (let r = 0; r < R; r++) {
          const o = base+4*r;
          const a0r = spinors[o], a0i = spinors[o+1], a1r = spinors[o+2], a1i = spinors[o+3];
          const n0r = g[0]*a0r-g[4]*a0i+g[1]*a1r-g[5]*a1i;
          const n0i = g[0]*a0i+g[4]*a0r+g[1]*a1i+g[5]*a1r;
          const n1r = g[2]*a0r-g[6]*a0i+g[3]*a1r-g[7]*a1i;
          const n1i = g[2]*a0i+g[6]*a0r+g[3]*a1i+g[7]*a1r;
          const len = Math.hypot(n0r,n0i,n1r,n1i);
          if (!Number.isFinite(len)) throw Error("Invalid learned operator output.");
          if (len > 0) {
            spinors[o] = n0r/len; spinors[o+1] = n0i/len;
            spinors[o+2] = n1r/len; spinors[o+3] = n1i/len;
            w[2*r] *= len; w[2*r+1] *= len;
          } else {
            w[2*r] = 0; w[2*r+1] = 0;
          }
          maxW = Math.max(maxW,Math.hypot(w[2*r],w[2*r+1]));
        }
        if (!(maxW > 0) || !Number.isFinite(maxW)) throw Error("Invalid learned operator output.");
        if (maxW < 1e-3 || maxW > 1e3) {
          for (let j = 0; j < 2*R; j++) w[j] /= maxW;
        }
        continue;
      }

      const ia = wireIdx.get(a), ib = wireIdx.get(b);
      const baseA = ia*cap*4, baseB = ib*cap*4;
      let anySplit = false;
      for (let r = 0; r < R; r++) {
        const wr = w[2*r], wi = w[2*r+1];
        if (wr === 0 && wi === 0) { splits[r] = null; continue; }
        const oa = baseA+4*r, ob = baseB+4*r;
        const a0r = spinors[oa], a0i = spinors[oa+1], a1r = spinors[oa+2], a1i = spinors[oa+3];
        const b0r = spinors[ob], b0i = spinors[ob+1], b1r = spinors[ob+2], b1i = spinors[ob+3];
        phi[0] = a0r*b0r-a0i*b0i; phi[1] = a0r*b0i+a0i*b0r;
        phi[2] = a0r*b1r-a0i*b1i; phi[3] = a0r*b1i+a0i*b1r;
        phi[4] = a1r*b0r-a1i*b0i; phi[5] = a1r*b0i+a1i*b0r;
        phi[6] = a1r*b1r-a1i*b1i; phi[7] = a1r*b1i+a1i*b1r;
        for (let row = 0; row < 4; row++) {
          let xr = 0, xi = 0;
          for (let col = 0; col < 4; col++) {
            const gr = g[4*row+col], gi = g[16+4*row+col];
            xr += gr*phi[2*col]-gi*phi[2*col+1];
            xi += gr*phi[2*col+1]+gi*phi[2*col];
          }
          mapped[2*row] = xr; mapped[2*row+1] = xi;
        }
        const svd = svd2x2(
          mapped[0],mapped[1],mapped[2],mapped[3],
          mapped[4],mapped[5],mapped[6],mapped[7],
        );
        if (!Number.isFinite(svd.s1)) throw Error("Invalid learned operator output.");
        splits[r] = svd;
        if (Math.hypot(svd.zr,svd.zi) > 1e-12*svd.s1) anySplit = true;
      }

      if (!anySplit) {
        let maxW = 0;
        for (let r = 0; r < R; r++) {
          const svd = splits[r];
          if (!svd || !(svd.s1 > 0)) { w[2*r] = 0; w[2*r+1] = 0; continue; }
          const oa = baseA+4*r, ob = baseB+4*r;
          spinors[oa] = svd.u10r; spinors[oa+1] = svd.u10i;
          spinors[oa+2] = svd.u11r; spinors[oa+3] = svd.u11i;
          spinors[ob] = svd.v10r; spinors[ob+1] = svd.v10i;
          spinors[ob+2] = svd.v11r; spinors[ob+3] = svd.v11i;
          w[2*r] *= svd.s1; w[2*r+1] *= svd.s1;
          maxW = Math.max(maxW,Math.hypot(w[2*r],w[2*r+1]));
        }
        if (!(maxW > 0) || !Number.isFinite(maxW)) throw Error("Invalid learned operator output.");
        if (maxW < 1e-3 || maxW > 1e3) {
          for (let j = 0; j < 2*R; j++) w[j] /= maxW;
        }
        continue;
      }

      const candidates = [];
      for (let r = 0; r < R; r++) {
        const svd = splits[r];
        if (!svd) continue;
        const wr = w[2*r], wi = w[2*r+1];
        if (svd.s1 > 0) {
          const cwr = wr*svd.s1, cwi = wi*svd.s1;
          candidates.push({
            parent:r, wr:cwr, wi:cwi, mag2:cwr*cwr+cwi*cwi,
            u0r:svd.u10r,u0i:svd.u10i,u1r:svd.u11r,u1i:svd.u11i,
            v0r:svd.v10r,v0i:svd.v10i,v1r:svd.v11r,v1i:svd.v11i,
          });
        }
        const zMag = Math.hypot(svd.zr,svd.zi);
        if (zMag > 1e-12*svd.s1) {
          const cwr = wr*svd.zr - wi*svd.zi, cwi = wr*svd.zi + wi*svd.zr;
          candidates.push({
            parent:r, wr:cwr, wi:cwi, mag2:cwr*cwr+cwi*cwi,
            u0r:svd.u20r,u0i:svd.u20i,u1r:svd.u21r,u1i:svd.u21i,
            v0r:svd.v20r,v0i:svd.v20i,v1r:svd.v21r,v1i:svd.v21i,
          });
        }
      }

      // Coherently recombine collinear product branches using a phase-invariant
      // wire-population fingerprint to reject non-collinear pairs in O(1).
      const fp = new Float64Array(R);
      for (let i = 0; i < m; i++) {
        if (i === ia || i === ib) continue;
        const wIdx = i+1, rowOff = i*cap*4;
        for (let r = 0; r < R; r++) {
          const o = rowOff+4*r;
          fp[r] += wIdx*(spinors[o]*spinors[o]+spinors[o+1]*spinors[o+1]);
        }
      }
      for (let j = 0; j < candidates.length; j++) {
        const cj = candidates[j];
        if (!(cj.mag2 > 0)) continue;
        for (let k = j+1; k < candidates.length; k++) {
          const ck = candidates[k];
          if (!(ck.mag2 > 0) || cj.parent === ck.parent) continue;
          if (Math.abs(fp[cj.parent]-fp[ck.parent]) > 1e-5) continue;
          const ur = cj.u0r*ck.u0r+cj.u0i*ck.u0i+cj.u1r*ck.u1r+cj.u1i*ck.u1i;
          const ui = cj.u0r*ck.u0i-cj.u0i*ck.u0r+cj.u1r*ck.u1i-cj.u1i*ck.u1r;
          if (ur*ur+ui*ui < 1-1e-10) continue;
          const vr = cj.v0r*ck.v0r+cj.v0i*ck.v0i+cj.v1r*ck.v1r+cj.v1i*ck.v1i;
          const vi = cj.v0r*ck.v0i-cj.v0i*ck.v0r+cj.v1r*ck.v1i-cj.v1i*ck.v1r;
          let ovr = ur*vr-ui*vi, ovi = ur*vi+ui*vr;
          if (ovr*ovr+ovi*ovi < 1-1e-10) continue;
          let collinear = true;
          for (let i = 0; i < m; i++) {
            if (i === ia || i === ib) continue;
            const oj = (i*cap+cj.parent)*4, ok = (i*cap+ck.parent)*4;
            const sr = spinors[oj]*spinors[ok]+spinors[oj+1]*spinors[ok+1]+spinors[oj+2]*spinors[ok+2]+spinors[oj+3]*spinors[ok+3];
            const si = spinors[oj]*spinors[ok+1]-spinors[oj+1]*spinors[ok]+spinors[oj+2]*spinors[ok+3]-spinors[oj+3]*spinors[ok+2];
            const nr = ovr*sr-ovi*si, ni = ovr*si+ovi*sr;
            ovr = nr; ovi = ni;
            if (ovr*ovr+ovi*ovi < 1-1e-10) { collinear = false; break; }
          }
          if (collinear) {
            cj.wr += ovr*ck.wr - ovi*ck.wi;
            cj.wi += ovr*ck.wi + ovi*ck.wr;
            cj.mag2 = cj.wr*cj.wr + cj.wi*cj.wi;
            ck.mag2 = 0;
          }
        }
      }

      const alive = candidates.filter(c => c.mag2 > 0);
      if (!alive.length) throw Error("Invalid learned operator output.");
      if (alive.length > cap) {
        truncated = true;
        alive.sort((x,y) => y.mag2 - x.mag2);
        alive.length = cap;
      }
      R = alive.length;
      let maxW = 0;
      for (let r = 0; r < R; r++) {
        const c = alive[r];
        w[2*r] = c.wr; w[2*r+1] = c.wi;
        maxW = Math.max(maxW,Math.sqrt(c.mag2));
        for (let i = 0; i < m; i++) {
          const dst = (i*cap+r)*4;
          if (i === ia) {
            nextSpinors[dst] = c.u0r; nextSpinors[dst+1] = c.u0i;
            nextSpinors[dst+2] = c.u1r; nextSpinors[dst+3] = c.u1i;
          } else if (i === ib) {
            nextSpinors[dst] = c.v0r; nextSpinors[dst+1] = c.v0i;
            nextSpinors[dst+2] = c.v1r; nextSpinors[dst+3] = c.v1i;
          } else {
            const src = (i*cap+c.parent)*4;
            nextSpinors[dst] = spinors[src]; nextSpinors[dst+1] = spinors[src+1];
            nextSpinors[dst+2] = spinors[src+2]; nextSpinors[dst+3] = spinors[src+3];
          }
        }
      }
      if (!(maxW > 0) || !Number.isFinite(maxW)) throw Error("Invalid learned operator output.");
      for (let j = 0; j < 2*R; j++) w[j] /= maxW;
      const tmp = spinors; spinors = nextSpinors; nextSpinors = tmp;
    }

    const psi = Array.from({length:m}, (_,i) => {
      const row = new Float64Array(4*R);
      for (let r = 0; r < R; r++) {
        const src = (i*cap+r)*4;
        row[4*r] = spinors[src]; row[4*r+1] = spinors[src+1];
        row[4*r+2] = spinors[src+2]; row[4*r+3] = spinors[src+3];
      }
      return row;
    });
    const weights = w.slice(0,2*R);
    const right = buildRight(psi,advance);
    let totalMass = 0, t = 0;
    const v0 = psi[0], g0 = right[0];
    for (let a = 0; a < 2*R; a += 2) {
      for (let b = a; b < 2*R; b += 2, t += 2) {
        const pair = a === b ? 1 : 2;
        const wr = pair*(weights[a]*weights[b]+weights[a+1]*weights[b+1]);
        const wi = pair*(weights[a]*weights[b+1]-weights[a+1]*weights[b]);
        const gr = wr*g0[t]-wi*g0[t+1], gi = wr*g0[t+1]+wi*g0[t];
        const pa = 2*a, pb = 2*b;
        const sr = v0[pa]*v0[pb]+v0[pa+1]*v0[pb+1]+v0[pa+2]*v0[pb+2]+v0[pa+3]*v0[pb+3];
        const si = v0[pa]*v0[pb+1]-v0[pa+1]*v0[pb]+v0[pa+2]*v0[pb+3]-v0[pa+3]*v0[pb+2];
        totalMass += gr*sr - gi*si;
      }
    }
    if (!(totalMass > 0) || !Number.isFinite(totalMass)) throw Error("Non-finite neural projection.");
    const scaleNorm = 1/Math.sqrt(totalMass);
    for (let j = 0; j < weights.length; j++) weights[j] *= scaleNorm;
    return {psi,weights,right,truncated};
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
    const truncatedWire = new Uint8Array(n);
    let done = 0;
    for (const part of registers(n,ops,batch,mode)) {
      const {wires} = part;
      const state = projectSpinors(part,value => prepare(done+value));
      const estimates = projectedBloch(state,() => {});
      wires.forEach((q,i) => {
        decoder[q] = {psi:state.psi[i],weights:state.weights,effect:state.right[i],previous:wires[i-1]};
        bloch[q] = estimates[i];
        if (state.truncated) truncatedWire[q] = 1;
      });
      done += wires.length;
      prepare(done);
    }
    const b4 = bloch.map((r,q) => [...r, n === 1 ? 1 : r[2]*bloch[(q+1)%n][2]]);
    const obs = observables(h,b4);
    for (let q = 0; q < n; q++) {
      if (!truncatedWire[q]) continue;
      const r = bloch[q], corr = obs[q];
      const residual = Math.max(0,1-r[0]*r[0]-r[1]*r[1]-r[2]*r[2]);
      for (let j = 0; j < 3; j++) r[j] += residual*corr[j];
      const len = Math.hypot(r[0],r[1],r[2]);
      if (len > 1) { r[0] /= len; r[1] /= len; r[2] /= len; }
      for (let j = 0; j < 8; j++) h[q*dim+j] += corr[j];
    }
    const prefix = preparePrefix(h);
    prepareReadout(h).forEach((neural,q) => { decoder[q].neural = neural; });
    prepare(2*n);
    return {bloch,wire,decoder,prefix,projected:n,amplitudes:0};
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
