// Gaussian CDF via an erf approximation, absolute error below 1.5e-7.
function gelu(x) {
  const z = Math.abs(x) * Math.SQRT1_2, t = 1 / (1 + 0.3275911 * z);
  const p = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t;
  return x * 0.5 * (1 + Math.sign(x) * (1 - p * Math.exp(-z*z)));
}

// Evaluate the native measurement MLP for this prefix. Only its last
// two inputs (conditional log probabilities) change with the shot bits.
function readoutBit({head,mean,sumSquares,projection},p,one) {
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
  const odds = logP-logOne+scale*difference;
  if (!Number.isFinite(odds)) throw Error("Non-finite neural prediction. Check weights and angles.");
  // Retain the minority probability even when the larger rounds to 1.
  const tail = Math.exp(-Math.abs(odds)), low = tail/(1+tail), high = 1/(1+tail);
  return odds < 0 ? {p:low,one:high} : {p:high,one:low};
}

// The page and its Blob worker share this predictor and the readout above.
function createModel(pack) {
  const singles = "ID H X Y Z S SDG T TDG SX SXDG RX RY RZ P U".split(" ");
  const pairs = "CX CY CZ CH SWAP ISWAP CP CRX CRY CRZ RZZ RXX RYY".split(" ");
  const {frequencies: K, width, dim, network, attentionHeads, mixers} = pack || {};
  const features = 6 * K + 7;
  const integer = n => Number.isSafeInteger(n) && n >= 0;
  if (pack?.format !== "arch-v2-neural-2" || !network ||
      !integer(mixers) || !mixers || !integer(attentionHeads) || !attentionHeads || dim % attentionHeads ||
      !integer(dim) || !dim || dim % 8 ||
      !integer(K) || !integer(width) || width < 1 ||
      typeof pack.label !== "string" || !pack.label.trim() || pack.label.length > 120 ||
      !integer(pack.step) || !integer(pack.epoch) || !Array.isArray(pack.heads) || pack.heads.length !== 2) {
    throw Error("This version needs the recurrent network. Re-export the .pt file with export_weights.py.");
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
  const layers = {};
  function layer(name,rows,cols = 1) {
    layers[name] = {weight:unpack(network[name]?.weight,rows*cols), bias:unpack(network[name]?.bias,rows)};
  }
  for (const spec of [
    ["gate_enc.0",width,dim+features+40], ["gate_enc.2",dim,width], ["gate_enc.3",dim],
    ["ln_h",dim], ["mat_1q",64,dim], ["mat_2q",256,dim],
    ["op_1q.0",width,3*dim], ["op_1q.2",2*dim,width],
    ["op_2q.0",width,5*dim], ["op_2q.2",4*dim,width],
    ["readout_mlp.0",dim+2], ["readout_mlp.1",width,dim+2], ["readout_mlp.3",2,width],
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
        tokens.push({row, pair, f:encode(params)});
      }
      ids[i] = id;
    }
    const batch = tokens.map(t => {
      const {row,f} = t;
      const u1 = synthesize(heads[0],row,f), u2 = synthesize(heads[1],row,f);
      t.operator = t.pair ? u2 : u1;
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

  // The training decoder takes two log-probability features alongside h.
  // Produce these from the learned complex outputs. This bilinear change
  // of basis maps a predicted operator to real X/Y/Z feature weights.
  // Each row in the batch is independent of register width and shot count.
  function basis(d) {
    return Array.from({length:d*d},(_,a) => {
      const left = a >> 2, right = a & 3;
      const flip = +(right === 1 || right === 2) + 2*+(left === 1 || left === 2);
      const signs = +(right >= 2) + 2*+(left >= 2);
      const phase = +(right === 2) + +(left === 2);
      return {flip, phase, sign:Array.from({length:d},(_,j) => (j&signs) === 1 || (j&signs) === 2 ? -1 : 1)};
    });
  }
  const bases = {2:basis(2),4:basis(4)};
  function featureWeights(u,d) {
    const size = d*d, W = new Float64Array(size*size);
    for (let p = 0; p < size; p++) {
      const a = bases[d][p];
      for (let q = 0; q < size; q++) {
        const b = bases[d][q];
        let real = 0, imag = 0;
        for (let i = 0; i < d; i++) {
          for (let j = 0; j < d; j++) {
            const k = i*d+(j^b.flip), l = (i^a.flip)*d+j, sign = a.sign[i]*b.sign[j];
            real += sign*(u[k]*u[l]+u[k+size]*u[l+size]);
            imag += sign*(u[k+size]*u[l]-u[k]*u[l+size]);
          }
        }
        const phase = (a.phase+b.phase)&3;
        W[p*size+q] = (phase === 0 ? real : phase === 1 ? -imag : phase === 2 ? -real : imag)/d;
      }
    }
    return W;
  }

  // Reduce predicted local features and centered pair features. Only
  // observed interactions have edge rows. No global amplitude array.
  function featuresForReadout(n,ops,{tokens,ids},mode,progress,groups) {
    for (const t of tokens) {
      const u = mode === "raw" ? t.operator : unitary(t.operator.slice());
      t.features = featureWeights(u,t.pair ? 4 : 2);
    }
    const grouped = new Uint8Array(n);
    for (const group of groups) if (group.joint) {
      for (const q of group.qs) grouped[q] = 1;
    }
    const bloch = Array.from({length:n},() => [0,0,1]);
    const links = Array.from({length:n},() => new Map());
    const x = new Float64Array(16), y = new Float64Array(16);
    const bound = v => {
      const r = Math.hypot(...v);
      return r > 1 ? v.map(z => z/r) : v;
    };
    // Keep a per-wire history of linear responses. Compose adjacent
    // intervals once so a high fan-out wire never revisits all its earlier
    // neighbors for every new interaction.
    const history = Array.from({length:n},() => []);
    function multiply(a,b) {
      const out = new Float64Array(9);
      for (let i = 0; i < 9; i += 3) for (let j = 0; j < 3; j++)
        out[i+j] = a[i]*b[j]+a[i+1]*b[3+j]+a[i+2]*b[6+j];
      return out;
    }
    const transpose = x => [x[0],x[3],x[6],x[1],x[4],x[7],x[2],x[5],x[8]];
    function record(q,step) {
      const log = history[q], end = log.length+1;
      let start = end-1, block = step;
      for (let span = 2; end%span === 0; span *= 2) {
        const prev = log[start-1];
        block = multiply(block,prev.block);
        start = prev.start;
      }
      log.push({start,block,step});
    }
    function advance(q,start,x) {
      const log = history[q];
      let end = log.length, value;
      while (end > start) {
        const entry = log[end-1], full = entry.start >= start;
        const m = full ? entry.block : entry.step;
        value = value ? multiply(value,m) : m;
        end = full ? entry.start : end-1;
      }
      return value ? multiply(value,x) : x;
    }
    function resolve(edge,q) {
      const {a,b,i,j,c} = edge;
      const value = advance(b,j,transpose(advance(a,i,c)));
      return q === a ? transpose(value) : value;
    }
    // A wire can hand phase information to a partner and get it back.
    // Retain the joint response to each of its three incoming features
    // until it switches partners. Other wires still use the local history.
    const pending = new Array(n);
    function transport(channels,q,start,before,now,stride) {
      if (start === history[q].length) return channels;
      const J = advance(q,start,[1,0,0,0,1,0,0,0,1]);
      const out = channels.slice();
      for (let k = 0; k < 4; k++) {
        const base = k*(stride === 4 ? 1 : 4);
        for (let i = 0; i < 3; i++) {
          let value = now[i]*channels[base];
          for (let j = 0; j < 3; j++) {
            value += J[3*i+j]*(channels[base+(j+1)*stride]-before[j]*channels[base]);
          }
          out[base+(i+1)*stride] = value;
        }
      }
      return out;
    }
    for (let t = 0; t < ops.length; t++) {
      if (!(t%1024)) progress(.73+.07*t/ops.length,"Reducing output features");
      const [a,b] = ops[t].qs, pair = b !== undefined;
      // Closed regions use their joint response directly at readout.
      if (grouped[a]) continue;
      const A = bloch[a], B = bloch[b], stride = pair ? 4 : 1, size = 4*stride;
      const W = tokens[ids[t]].features, edge = links[a].get(b);
      const previous = edge && resolve(edge,a);
      x[0] = 1;
      for (let i = 0; i < 3; i++) {
        x[(i+1)*stride] = A[i];
        if (!pair) continue;
        x[i+1] = B[i];
        for (let j = 0; j < 3; j++) x[4*i+j+5] = A[i]*B[j]+(previous?.[3*i+j] ?? 0);
      }
      for (let i = 0, k = 0; i < size; i++) {
        let v = 0;
        for (let j = 0; j < size; j++) v += W[k++]*x[j];
        y[i] = v;
      }
      if (!(y[0] > 0) || !Number.isFinite(y[0])) throw Error("Invalid neural features. Check the active weights.");
      for (let i = 1; i < size; i++) y[i] /= y[0];
      bloch[a] = bound([y[stride],y[2*stride],y[3*stride]]);
      if (pair) bloch[b] = bound([y[1],y[2],y[3]]);
      // Differentiate the full learned pair response before reducing it
      // to a local response for older correlations. The first axis of
      // each saved channel belongs to q, independent of operand order.
      function update(q,partner,s,own,other) {
        if (links[q].size === +(previous !== undefined)) return;
        const saved = pair && pending[q]?.partner === partner ? pending[q] : null;
        const J = new Float64Array(9), channels = [];
        const index = i => pair && s === 1 ? (i%4)*4+(i>>2) : i;
        for (let j = 0; j < 3; j++) {
          let dx;
          if (saved) {
            dx = transport(saved.channels[j],q,saved.i,saved.own,own,4);
            dx = transport(dx,partner,saved.k,saved.other,other,1);
          } else {
            dx = new Float64Array(size);
            dx[(j+1)*stride] = 1;
            if (pair) for (let k = 0; k < 3; k++) dx[4*(j+1)+k+1] = other[k];
          }
          const dy = new Float64Array(size);
          for (let r = 1; r < size; r++) {
            const row = index(r);
            let v = 0;
            for (let i = 1; i < size; i++) {
              const col = index(i);
              v += (W[row*size+col]-y[row]*W[col])*dx[i];
            }
            dy[r] = v/y[0];
          }
          for (let i = 0; i < 3; i++) J[3*i+j] = dy[(i+1)*stride];
          channels.push(dy);
        }
        return {J,channels,start:saved ? saved.i-1 : history[q].length};
      }
      const left = update(a,b,stride,A,B);
      const right = pair && update(b,a,1,B,A);
      // Repeated visits replace the earlier projection. Only local gates
      // have touched this wire since, so no other edge references that span.
      function commit(q,response) {
        if (!response) return;
        history[q].length = response.start;
        record(q,response.J);
      }
      commit(a,left);
      if (pair) {
        commit(b,right);
        function remember(q,partner,response) {
          pending[q] = response && {partner,channels:response.channels,
            i:history[q].length, k:history[partner].length, own:bloch[q], other:bloch[partner]};
        }
        remember(a,b,left);
        remember(b,a,right);
        const c = new Float64Array(9);
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
          c[i*3+j] = y[4*i+j+5]-bloch[a][i]*bloch[b][j];
        }
        const next = {a,b,c,i:history[a].length,j:history[b].length};
        links[a].set(b,next);
        links[b].set(a,next);
      }
    }
    const explained = new Float64Array(n);
    for (let a = 0; a < n; a++) for (const [b,edge] of links[a]) {
      if (a >= b) continue;
      const correlations = resolve(edge,a);
      let energy = 0;
      for (const c of correlations) energy += c*c;
      explained[a] = Math.max(explained[a],energy);
      explained[b] = Math.max(explained[b],energy);
      links[a].set(b,correlations[8]);
      links[b].set(a,correlations[8]);
    }
    return {bloch,links,explained};
  }

  // Include the incoming and outgoing partners of a two-wire operation.
  // Operations on disjoint wires never change these neighborhoods.
  function readoutGroups(n,ops) {
    const parent = Array.from({length:n},(_,q) => q);
    function root(q) {
      while (parent[q] !== q) q = parent[q] = parent[parent[q]];
      return q;
    }
    const contacts = new Array(ops.length);
    function visit(start,end,step) {
      const last = new Array(n);
      for (let t = start; t !== end; t += step) {
        const [a,b] = ops[t].qs;
        if (b === undefined) continue;
        const region = contacts[t] ??= new Set([a,b]);
        if (last[a] !== undefined) region.add(last[a]);
        if (last[b] !== undefined) region.add(last[b]);
        last[a] = b;
        last[b] = a;
        if (step > 0) parent[root(a)] = root(b);
      }
    }
    visit(0,ops.length,1);
    visit(ops.length-1,-1,-1);
    const groups = new Map();
    for (let q = 0; q < n; q++) {
      const id = root(q);
      if (!groups.has(id)) groups.set(id,{qs:[],steps:[],joint:false});
      groups.get(id).qs.push(q);
    }
    for (let t = 0; t < ops.length; t++) {
      const group = groups.get(root(ops[t].qs[0]));
      group.steps.push(t);
    }
    // Two overlapping responses can carry a common pair through an
    // intervening change of partners. Only combine them if their union
    // accounts for every wire in the connected group.
    for (const group of groups.values()) {
      const width = group.qs.length;
      let largest = 0;
      for (const t of group.steps) largest = Math.max(largest,contacts[t]?.size ?? 0);
      if (largest === width) { group.joint = true; continue; }
      // A union with two shared wires contains at most |A|+|B|-2 wires.
      if (2*largest-2 < width) continue;
      const regions = new Map();
      for (const t of group.steps) {
        const a = contacts[t];
        if (!a || a.size+largest-2 < width) continue;
        const key = [...a].sort((x,y) => x-y).join(",");
        if (regions.has(key)) continue;
        for (const b of regions.values()) {
          if (a.size+b.size-2 >= width && group.qs.every(q => a.has(q) || b.has(q))) {
            group.joint = true;
            break;
          }
        }
        if (group.joint) break;
        regions.set(key,a);
      }
    }
    return groups.values();
  }

  // Apply each predicted feature map on its own axes while carrying the
  // response on the other axes. Index digits are I, X, Y and Z. No basis
  // probabilities or amplitudes are stored in these channels.
  function jointResponse({qs,steps},ops,{tokens,ids},bloch,mode,advance) {
    const stride = new Map(qs.map((q,i) => [q,4**i]));
    const v = new Float64Array(4**qs.length);
    v[0] = 1;
    for (const s of stride.values()) v.copyWithin(3*s,0,s);
    const x = new Float64Array(16), indices = new Int32Array(16);
    for (const t of steps) {
      const [a,b] = ops[t].qs, A = stride.get(a), B = stride.get(b);
      const W = tokens[ids[t]].features, size = B ? 16 : 4;
      for (let k = 0; k < size; k++) indices[k] = B ? (k>>2)*A+(k%4)*B : k*A;
      const lo = B ? Math.min(A,B) : A, hi = B ? Math.max(A,B) : v.length;
      for (let block = 0; block < v.length; block += 4*hi) {
        for (let j = block; j < block+hi; j += 4*lo) {
          for (let k = j; k < j+lo; k++) {
            if (!B) {
              const a = v[k], b = v[k+A], c = v[k+2*A], d = v[k+3*A];
              v[k] = W[0]*a+W[1]*b+W[2]*c+W[3]*d;
              v[k+A] = W[4]*a+W[5]*b+W[6]*c+W[7]*d;
              v[k+2*A] = W[8]*a+W[9]*b+W[10]*c+W[11]*d;
              v[k+3*A] = W[12]*a+W[13]*b+W[14]*c+W[15]*d;
              continue;
            }
            for (let c = 0; c < 16; c++) x[c] = v[k+indices[c]];
            for (let r = 0, p = 0; r < 16; r++) {
              let value = 0;
              for (let c = 0; c < 16; c += 4, p += 4) {
                value += W[p]*x[c]+W[p+1]*x[c+1]+W[p+2]*x[c+2]+W[p+3]*x[c+3];
              }
              v[k+indices[r]] = value;
            }
          }
        }
      }
      if (!(v[0] > 0) || !Number.isFinite(v[0])) throw Error("Invalid joint readout features.");
      if (mode === "raw") {
        const norm = v[0];
        for (let k = 0; k < v.length; k++) v[k] /= norm;
      }
      advance(v.length);
    }
    const norm = v[0];
    // A measured 0 projects onto I+Z and a 1 onto I-Z. Carry the
    // coefficients, so the actual prefix selects signs at sampling time.
    const parents = [], axes = [0], rows = [];
    for (const [q,s] of stride) {
      bloch[q] = [v[s]/norm,v[2*s]/norm,v[3*s]/norm];
      const even = Float64Array.from(axes,i => v[i]/norm);
      const odd = Float64Array.from(axes,i => v[i+3*s]/norm);
      const neighbor = stride.get((q+1)%bloch.length);
      const zz = neighbor ? v[3*(s+neighbor)]/norm : undefined;
      rows.push({q,parents:parents.slice(),even,odd,zz});
      parents.push(q);
      for (let i = 0, count = axes.length; i < count; i++) axes.push(axes[i]+3*s);
    }
    return rows;
  }

  // Follow a product of measured Z axes back to the input features.
  // Each predicted map acts on one or two feature vectors. For a pair,
  // project the joint response onto its two local directions. This is
  // exact for a product response, including a Pauli string of any length.
  function parityResponse(steps,ops,{tokens,ids},wire,start,last,end,z) {
    for (let i = start; i < end; i++) {
      const a = z[wire[i]];
      a[0] = +(i > last);
      a[1] = a[2] = 0;
      a[3] = +(i <= last);
    }
    const x = new Float64Array(16), y = new Float64Array(16);
    let weight = 1;
    for (let k = steps.length-1; k >= 0; k--) {
      const t = steps[k], [a,b] = ops[t].qs;
      const A = z[a], B = z[b], W = tokens[ids[t]].features;
      // Gates outside the backwards cone of a measurement have no
      // effect on it. Reuse the scratch arrays across nested prefixes.
      if (A[0] === 1 && !A[1] && !A[2] && !A[3] &&
          (!B || (B[0] === 1 && !B[1] && !B[2] && !B[3]))) continue;
      const size = B ? 16 : 4;
      for (let i = 0; i < size; i++) x[i] = B ? A[i>>2]*B[i%4] : A[i];
      y.fill(0);
      for (let i = 0, p = 0; i < size; i++) {
        for (let j = 0; j < size; j++) y[j] += W[p++]*x[i];
      }
      if (!B) {
        A.set(y.subarray(0,4));
        continue;
      }
      // Use the strongest column to orient the projection. Include all
      // columns in the response and retain its length as the signal weight.
      let column = 0, length = 0;
      for (let j = 0; j < 4; j++) {
        const v = y[j]**2+y[4+j]**2+y[8+j]**2+y[12+j]**2;
        if (v > length) { length = v; column = j; }
      }
      if (!length) return 0;
      length = Math.sqrt(length);
      for (let i = 0; i < 4; i++) A[i] = y[4*i+column]/length;
      B.fill(0);
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) B[j] += A[i]*y[4*i+j];
      const norm = Math.sqrt(B[0]**2+B[1]**2+B[2]**2+B[3]**2);
      if (!norm) return 0;
      weight *= norm;
      for (let j = 0; j < 4; j++) B[j] /= norm;
    }
    for (let i = start; i < end; i++) {
      const v = z[wire[i]];
      weight *= v[0]+v[3];
    }
    return weight/Math.max(1,Math.abs(weight));
  }

  // Encode the circuit once. All shot prefixes share the resulting features.
  function forward(n,ops,mode,progress = () => {},prepare = () => {}) {
    const batch = encodeBatch(ops);
    progress(.18,"Encoding circuit");
    const h = scan(n,ops,batch,progress);
    progress(.72,"Projecting neural outputs");
    const groups = [...readoutGroups(n,ops)];
    const {bloch,links,explained} = featuresForReadout(n,ops,batch,mode,progress,groups);
    mix(h,ops,batch,f => progress(.8+.2*f,"Cross-wire attention"));
    progress(1,"Circuit encoded");
    prepare(0);
    const wire = [];
    const joint = new Map(), parity = new Map(), first = new Set(), seen = new Uint8Array(n);
    const work = groups.reduce((sum,g) => sum+g.steps.length*
      (g.joint ? 4**g.qs.length : g.qs.length-1),0);
    let done = 0;
    function advance(units) {
      done += units;
      if (work) prepare(n*done/work);
    }
    for (const group of groups) {
      first.add(group.qs[0]);
      if (group.joint) {
        const rows = jointResponse(group,ops,batch,bloch,mode,advance);
        for (const row of rows) {
          wire.push(row.q);
          joint.set(row.q,row);
        }
        continue;
      }
      // Visit related wires together. Keep the positions of output bits
      // independent of the order used to draw the measurement.
      const start = wire.length, root = group.qs[0];
      wire.push(root);
      seen[root] = 1;
      for (let j = start; j < wire.length; j++) {
        for (const q of links[wire[j]].keys()) if (!seen[q]) {
          wire.push(q);
          seen[q] = 1;
        }
      }
      if (group.qs.length > 2) {
        const scratch = [];
        for (const q of group.qs) scratch[q] = new Float64Array(4);
        let prefix;
        for (let j = start+1; j < wire.length; j++) {
          const signal = parityResponse(group.steps,ops,batch,wire,start,j,wire.length,scratch);
          if (prefix !== undefined) parity.set(wire[j],{signal,prefix});
          prefix = signal;
          advance(group.steps.length);
        }
      }
    }
    const b4 = bloch.map((r,q) => {
      const other = (q+1)%n;
      const zz = n === 1 ? 1 : joint.get(q)?.zz ?? (r[2]*bloch[other][2]+(links[q].get(other) ?? 0));
      return [...r,zz];
    });
    const corrections = observables(h,b4);
    for (let q = 0; q < n; q++) {
      // Only apply a learned correction to the part of each wire's
      // variance unexplained by the local and pair features.
      const v = bloch[q];
      const residual = joint.has(q) ? 0 : Math.max(0,1-explained[q]-v[0]*v[0]-v[1]*v[1]-v[2]*v[2]);
      for (let j = 0; j < 3; j++) v[j] += residual*corrections[q][j];
      const length = Math.hypot(...v);
      if (length > 1) for (let j = 0; j < 3; j++) v[j] /= length;
    }
    prepare(n);
    const decoder = [];
    const prepared = prepareReadout(h);
    for (let i = 0; i < n; i++) {
      const q = wire[i], z = bloch[q][2], inputs = [];
      const row = {z,inputs,joint:joint.get(q),parity:parity.get(q),first:first.has(q)};
      if (!row.joint) {
        let total = 0;
        for (const [parent,c] of links[q]) {
          if (seen[parent] !== 2 || !c) continue;
          const a = bloch[parent][2];
          if (Math.abs(a) >= 1) continue;
          const weight = Math.abs(c)/Math.sqrt(1-a*a);
          total += weight;
          inputs.push({parent,weight,covariance:c,parentZ:a});
        }
        for (const edge of inputs) edge.weight /= total;
      }
      seen[q] = 2;
      if (inputs.length || row.joint || row.parity) row.neural = prepared[q];
      else row.base = readoutBit(prepared[q],(1+z)/2,(1-z)/2);
      decoder.push(row);
      if (!(i%256)) prepare(n+i);
    }
    prepare(2*n);
    return {bloch,wire,decoder};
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
    forward(2,ops,"learned");
    return {rmse: Math.sqrt(sum/count), parameters};
  }

  return {predict, unitary, reference, validate, encodeBatch, scan, mix, observables, readout, forward};
}
