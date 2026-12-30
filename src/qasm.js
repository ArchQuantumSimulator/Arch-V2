// OpenQASM 2 and 3 circuit parser. No eval, network includes or dynamic code from user input.
const QASM = (() => {
  const specs = new Map();
  function gates(names, arity, angles = 0) {
    for (const name of names.split(" ")) specs.set(name, {arity, angles});
  }
  gates("H X Y Z S SDG T TDG SX SXDG ID", 1);
  gates("RX RY RZ P", 1, 1);
  gates("U", 1, 3);
  gates("CX CY CZ CH SWAP ISWAP", 2);
  gates("CP CRX CRY CRZ RZZ RXX RYY", 2, 1);
  gates("CCX CSWAP", 3);
  const aliases = new Map(Object.entries({
    I: "ID", IDENTITY: "ID", CNOT: "CX", PHASE: "P", U1: "P", U3: "U",
    CU1: "CP", CPHASE: "CP", TOFFOLI: "CCX", FREDKIN: "CSWAP",
  }));
  const math = new Map(Object.entries({
    sin: Math.sin, cos: Math.cos, tan: Math.tan, exp: Math.exp, ln: Math.log, sqrt: Math.sqrt,
  }));
  const precedence = new Map([["+", 1], ["-", 1], ["*", 2], ["/", 2], ["%", 2], ["^", 3], ["**", 3]]);

  function lex(source) {
    const tokens = [];
    let line = 1;
    const pattern = /\/\/[^\n]*|\/\*[\s\S]*?\*\/|\s+|[\p{L}_][\p{L}_0-9]*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|"[^"\n]*"|->|\*\*|\+\+|./gu;
    for (const match of source.matchAll(pattern)) {
      const value = match[0];
      if (/^(?:\s|\/\/|\/\*)/.test(value)) line += value.split("\n").length - 1;
      else tokens.push({value, line, start: match.index});
    }
    tokens.push({value: "", line, start: source.length});
    return tokens;
  }

  function parse(source) {
    const tokens = lex(source);
    const registers = new Map(), definitions = new Map(), constants = new Map();
    const measured = new Map(), assigned = new Map(), expanding = new Set();
    let version = 2, deferred = false;
    const ops = [], labels = [], layers = [];
    let pos = 0, classical = 0, measureStart = source.length;

    const peek = () => tokens[pos].value;
    function fail(message, token = tokens[pos]) {
      throw Object.assign(Error(`Line ${token.line} · ${message}`), {line: token.line});
    }
    function eat(text) {
      if (peek() !== text) return false;
      pos++;
      return true;
    }
    function need(text) {
      if (!eat(text)) fail(`Expected '${text}'.`);
    }
    function id() {
      if (!/^[\p{L}_]/u.test(peek())) fail("Expected a name.");
      return tokens[pos++].value;
    }
    function list(item) {
      const values = [item()];
      while (eat(",")) values.push(item());
      return values;
    }
    function args(item) {
      if (!eat("(") || eat(")")) return [];
      const values = list(item);
      need(")");
      return values;
    }
    function angle(env = constants, min = 1) {
      const token = tokens[pos];
      let v;
      if (eat("-")) v = -angle(env, 3);
      else if (eat("+")) v = angle(env, 3);
      else if (eat("(")) {
        v = angle(env, 1);
        need(")");
      } else if (eat("pi") || eat("π")) v = Math.PI;
      else if (version === 3 && (eat("tau") || eat("τ"))) v = 2*Math.PI;
      else if (math.has(peek())) {
        const f = math.get(id());
        need("(");
        v = f(angle(env, 1));
        need(")");
      } else if (env.has(peek())) v = env.get(id());
      else if (constants.has(peek())) v = constants.get(id());
      else if (/^[\d.]/.test(peek())) v = Number(tokens[pos++].value);
      else fail("Expected an angle, number or pi.");
      while (precedence.get(peek()) >= min) {
        const op = tokens[pos++].value;
        if (version === 3 && op === "^") fail("Use ** for exponentiation in OpenQASM 3.", token);
        const power = op === "^" || op === "**";
        const rhs = angle(env, precedence.get(op) + (power ? 0 : 1));
        if (op === "+") v += rhs;
        if (op === "-") v -= rhs;
        if (op === "*") v *= rhs;
        if (op === "/") v /= rhs;
        if (power) v **= rhs;
        if (op === "%") v %= rhs;
      }
      if (!Number.isFinite(v)) fail("Angle must be finite.", token);
      return v;
    }
    function integer(env) {
      const token = tokens[pos], value = angle(env);
      if (!Number.isSafeInteger(value)) fail("Expected an integer expression.",token);
      return value;
    }
    function size() {
      need("[");
      const n = integer();
      if (n <= 0) fail("Expected a positive size.");
      need("]");
      return n;
    }
    function range() {
      const start = integer();
      if (!eat(":")) return [start];
      const second = integer(), hasStep = eat(":");
      const step = hasStep ? second : 1, end = hasStep ? integer() : second;
      if (!step) fail("Range step cannot be zero.");
      const values = [];
      for (let i = start; step > 0 ? i <= end : i >= end; i += step) values.push(i);
      return values;
    }
    function indices() {
      if (!eat("{")) return range();
      const items = list(() => integer());
      need("}");
      return items;
    }
    function operand(kind, wires) {
      const token = tokens[pos], name = id();
      if (wires) {
        if (!wires.has(name)) fail(`Unknown wire ${name}.`,token);
        return [wires.get(name)];
      }
      const reg = registers.get(name);
      if (reg?.kind !== kind) fail(`Unknown ${kind} ${name}.`,token);
      if (!eat("[")) return reg.ids;
      const keys = indices();
      need("]");
      if (!keys.length) fail("Empty register slice.",token);
      return keys.map(k => {
        if (k < 0 || k >= reg.ids.length) fail(`${name}[${k}] is out of range.`,token);
        return reg.ids[k];
      });
    }
    function controlled(op, control, token) {
      const {name,qs,params} = op;
      const add = (name, qs, params = []) => ({...op,name,qs,params});
      const target = qs[0], pair = [control,target];
      if (name === "GPHASE") return [add("P",[control],params)];
      if (name === "CX") return [add("CCX",[control,...qs])];
      if (name === "SWAP") return [add("CSWAP",[control,...qs])];
      if (specs.has("C"+name)) return [add("C"+name,pair,params)];
      const phase = {S: .5, SDG: -.5, T: .25, TDG: -.25}[name];
      if (phase) return [add("CP",pair,[Math.PI*phase])];
      if (name === "U") {
        const [theta,phi,lambda] = params;
        return [add("P",[control],[(phi+lambda)/2]), add("P",[target],[(lambda-phi)/2]),
          add("CX",pair), add("U",[target],[-theta/2,0,-(phi+lambda)/2]),
          add("CX",pair), add("U",[target],[theta/2,phi,0])];
      }
      fail(`No learned controlled decomposition for ${name}.`,token);
    }
    function inverse(sequence) {
      const dagger = {S:"SDG", SDG:"S", T:"TDG", TDG:"T", SX:"SXDG", SXDG:"SX"};
      return sequence.slice().reverse().flatMap(op => {
        if (op.name === "ISWAP") return [op,op,op];
        if (dagger[op.name]) return [{...op,name:dagger[op.name]}];
        if (!op.params.length) return [op];
        const [a,b,c] = op.params;
        return [{...op, params:op.name === "U" ? [-a,-c,-b] : [-a]}];
      });
    }

    // Expand a call before scheduling so inv and pow also work on whole macros.
    function invoke(env = constants, wires, sourceSpan) {
      const token = tokens[pos], controls = [];
      let exponent = 1;
      while (version === 3 && ["ctrl","negctrl","inv","pow"].includes(peek())) {
        const modifier = id(), values = args(() => integer(env));
        if (modifier === "inv" && !values.length) exponent *= -1;
        else if (modifier === "pow" && values.length === 1) exponent *= values[0];
        else if (["ctrl","negctrl"].includes(modifier) && values.length <= 1 && (values[0] ?? 1) > 0) {
          for (let i = 0; i < (values[0] ?? 1); i++) controls.push(modifier);
        } else fail(`Invalid ${modifier} modifier.`,token);
        need("@");
      }
      if (!Number.isSafeInteger(exponent)) fail("Expected an integer power.",token);
      const raw = id(), params = args(() => angle(env));
      const inputs = peek() === ";" ? [] : list(() => operand("qreg",wires));
      need(";");
      const span = sourceSpan || {start:token.start, end:tokens[pos-1].start+1, line:token.line};
      const count = inputs.reduce((n,g) => Math.max(n,g.length),1);
      if (inputs.some(x => x.length !== 1 && x.length !== count)) fail("Register widths differ.",token);
      const def = definitions.get(raw);
      let name = aliases.get(raw.toUpperCase()) || raw.toUpperCase();
      if (!def && name === "U2") {
        params.unshift(Math.PI/2);
        name = "U";
      }
      let spec = def || specs.get(name);
      if (version === 3 && name === "GPHASE") spec = {angles:1,arity:0};
      if (version === 3 && name === "CU") spec = {angles:4,arity:2};
      if (!spec) fail(`Unknown gate '${raw}'.`,token);
      if (params.length !== spec.angles || inputs.length !== spec.arity+controls.length) {
        fail(`${raw} takes ${spec.angles - (raw.toUpperCase()==="U2" ? 1 : 0)} angle(s) and ${spec.arity+controls.length} wire(s).`,token);
      }
      const out = [];
      for (let i = 0; i < count; i++) {
        const all = inputs.map(group => group[i] ?? group[0]);
        if (new Set(all).size !== all.length) fail("Gate operands must be distinct.",token);
        const qs = all.slice(controls.length);
        let seq = [{name,qs,params,...span}];
        if (def) {
          if (expanding.has(raw)) fail("Recursive gate definition.",token);
          expanding.add(raw);
          const resume = pos;
          const locals = new Map(def.params.map((key,j) => [key,params[j]]));
          const targets = new Map(def.inputs.map((key,j) => [key,qs[j]]));
          pos = def.body;
          seq = [];
          while (peek() !== "}") {
            for (const op of invoke(locals,targets,span)) seq.push(op);
          }
          expanding.delete(raw);
          pos = resume;
        } else if (name === "CU") {
          seq = [{...span,name:"P",qs:[qs[0]],params:[params[3]]},
                 ...controlled({...span,name:"U",qs:[qs[1]],params:params.slice(0,3)},qs[0],token)];
        }
        for (let j = controls.length-1; j >= 0; j--) {
          seq = seq.flatMap(op => controlled(op,all[j],token));
          if (controls[j] === "negctrl") {
            const flip = {...span,name:"X",qs:[all[j]],params:[]};
            seq = [flip,...seq,flip];
          }
        }
        if (exponent < 0) seq = inverse(seq);
        for (let k = 0; k < Math.abs(exponent); k++) for (const op of seq) out.push(op);
      }
      return out;
    }

    function emit(op) {
      if (op.name === "GPHASE") {
        if (op.qs.length || !labels.length) fail("Declare a qubit before gphase.");
        // X P(a) X P(a) = exp(ia) I. Both gates are neural predictions.
        for (let i = 0; i < 2; i++) {
          emit({...op,name:"P",qs:[0]});
          emit({...op,name:"X",qs:[0],params:[]});
        }
        return;
      }
      // Reserve space for control lines in the diagram.
      const first = Math.min(...op.qs), last = Math.max(...op.qs);
      let layer = 1;
      for (let i = first; i <= last; i++) layer = Math.max(layer,layers[i]+1);
      layers.fill(layer,first,last+1);
      ops.push({...op,layer});
    }
    function measurement(token, into) {
      measureStart = Math.min(measureStart,token.start);
      const q = operand("qreg");
      const c = into || (eat("->") ? operand("creg") : null);
      if (!c && version === 2) fail("Expected a classical destination.",token);
      if (c && c.length !== q.length) fail("Measurement widths differ.",token);
      for (const [i,wire] of q.entries()) {
        if (measured.has(wire) || (c && assigned.has(c[i]))) fail("Repeated measurement or destination.",token);
        measured.set(wire,c ? c[i] : null);
        if (c) assigned.set(c[i],wire);
      }
      need(";");
    }
    // Defer a measurement when its only subsequent use is classical
    // feed-forward. The original wire holds the control until readout.
    function conditional(token) {
      need("(");
      let enabled = !eat("!");
      const bits = operand("creg");
      if (bits.length !== 1 || !assigned.has(bits[0])) fail("Use one previously measured bit.",token);
      const control = assigned.get(bits[0]);
      if (peek() === "=" || peek() === "!") {
        const ne = eat("!");
        if (!ne) need("=");
        need("=");
        if (peek() !== "0" && peek() !== "1") fail("Compare a measured bit with 0 or 1.");
        if (ne !== (tokens[pos++].value === "0")) enabled = !enabled;
      }
      need(")");
      function branch(positive) {
        const block = eat("{"), body = [];
        while (!block || peek() !== "}") {
          for (const op of invoke()) {
            if (op.qs.some(q => measured.has(q))) fail("Conditional gates must target unmeasured wires.",token);
            for (const gate of controlled(op,control,token)) body.push(gate);
          }
          if (!block) break;
        }
        if (block) need("}");
        const span = {start:token.start,end:tokens[pos-1].start+1,line:token.line};
        const flip = {name:"X",qs:[control],params:[],...span};
        if (!positive) emit(flip);
        for (const gate of body) emit({...gate,...span});
        if (!positive) emit(flip);
      }
      branch(enabled);
      if (eat("else")) branch(!enabled);
      deferred = true;
    }
    function loop(token) {
      if (!eat("int") && !eat("uint")) fail("Use an integer loop variable.");
      if (peek() === "[") size();
      const key = id();
      need("in");
      const bracket = eat("[");
      if (!bracket && peek() !== "{") fail("Expected an integer range or set.");
      const values = indices();
      if (bracket) need("]");
      const block = eat("{"), start = pos;
      let end = start, depth = 1;
      while (depth && tokens[end]?.value) {
        const value = tokens[end++].value;
        if (!block && value === ";") break;
        if (value === "{") depth++;
        if (value === "}") depth--;
      }
      if (block && depth) fail("Unclosed loop.",token);
      if (!block && tokens[end-1].value !== ";") fail("Expected a loop body.",token);
      const old = constants.get(key);
      for (const v of values) {
        constants.set(key,v);
        pos = start;
        while (pos < end - Number(block)) statement(true);
      }
      if (old === undefined) constants.delete(key);
      else constants.set(key,old);
      pos = end;
      if (measureStart >= token.start && measureStart < tokens[end].start) measureStart = token.start;
    }

    function statement(inLoop = false) {
      const token = tokens[pos], v3 = version === 3;
      if (inLoop && ["qubit","bit","qreg","creg","const","let","gate","include"].includes(peek())) {
        fail("Use declarations outside loop bodies.");
      }
      if (eat("include")) {
        if (!eat('"qelib1.inc"') && !(v3 && eat('"stdgates.inc"'))) fail("Only built-in gate libraries are available.");
        need(";");
      } else if (v3 && eat("const")) {
        const type = id();
        if (!["uint","int","float","angle"].includes(type)) fail("Expected a numeric constant.",token);
        if (peek() === "[") size();
        const name = id();
        if (constants.has(name) || registers.has(name)) fail("Duplicate name.",token);
        need("=");
        const value = type.endsWith("int") ? integer() : angle();
        if (type === "uint" && value < 0) fail("Expected unsigned value.",token);
        constants.set(name,value);
        need(";");
      } else if (v3 && eat("let")) {
        const name = id();
        if (registers.has(name) || constants.has(name)) fail("Duplicate name.",token);
        need("=");
        const kind = registers.get(peek())?.kind;
        if (!kind) fail("Expected a register alias.");
        let ids = operand(kind);
        while (eat("++")) ids = ids.concat(operand(kind));
        registers.set(name,{kind,ids});
        need(";");
      } else if (eat("qreg") || eat("creg") || (v3 && (eat("qubit") || eat("bit")))) {
        const legacy = token.value.endsWith("reg"), quantum = token.value.startsWith("q");
        const scalar = !legacy && peek() !== "[";
        const width = legacy ? null : scalar ? 1 : size();
        const name = id(), count = legacy ? size() : width;
        if (registers.has(name) || constants.has(name)) fail(`Duplicate register ${name}.`,token);
        if (quantum && measured.size) fail("Declare qubits before measurement.",token);
        const base = quantum ? labels.length : classical;
        const ids = Array.from({length:count},(_,i) => base+i);
        registers.set(name,{kind:quantum ? "qreg" : "creg",ids});
        if (quantum) {
          for (let k = 0; k < count; k++) {
            labels.push(scalar ? name : name+"["+k+"]");
            layers.push(0);
          }
        } else classical += count;
        if (v3 && !quantum && eat("=")) {
          need("measure");
          measurement(token,ids);
        } else need(";");
      } else if (eat("gate")) {
        const name = id(), params = args(id), inputs = list(id);
        if (definitions.has(name) || specs.has(name.toUpperCase())) fail("Duplicate gate name.",token);
        if (new Set([...params,...inputs]).size !== params.length+inputs.length) fail("Repeated argument.",token);
        need("{");
        definitions.set(name,{params,inputs,body:pos,arity:inputs.length,angles:params.length});
        while (peek() && peek() !== "}") pos++;
        need("}");
      } else if (v3 && eat("for")) {
        loop(token);
      } else if (v3 && eat("if")) {
        conditional(token);
      } else if (eat("measure")) {
        measurement(token);
      } else if (v3 && registers.get(peek())?.kind === "creg") {
        const target = operand("creg");
        need("=");
        need("measure");
        measurement(token,target);
      } else if (eat("barrier")) {
        const qs = peek() === ";" ? labels.keys() : list(() => operand("qreg")).flat();
        const ids = Array.from(qs);
        const end = ids.reduce((x,i) => Math.max(x,layers[i]),0);
        for (const q of ids) layers[q] = end;
        need(";");
      } else if (eat("reset")) {
        const qs = operand("qreg");
        if (qs.some(q => layers[q] || measured.has(q))) fail("Only initial reset is supported.",token);
        need(";");
      } else {
        if (["if","while","opaque","def","defcal","delay","input","output","box"].includes(peek())) {
          fail(`'${peek()}' is outside the supported circuit subset.`);
        }
        for (const op of invoke()) {
          if (op.qs.some(q => measured.has(q))) fail("A measurement must be terminal on its wire.",token);
          emit(op);
        }
      }
    }
    if (eat("OPENQASM")) {
      if (eat("3.0") || eat("3")) version = 3;
      else if (!eat("2.0") && !eat("2")) fail("Use OpenQASM 2.0 or 3.0.");
      need(";");
    }
    while (peek()) statement();
    if (!labels.length) fail("Declare at least one qubit.");
    // Classical results contain assigned bits in classical declaration order.
    const readBits = [...measured].filter(([,c]) => c !== null).sort((a,b) => a[1]-b[1]).map(([q]) => q);
    return {version,n:labels.length,labels,ops,depth:layers.reduce((x,y) => Math.max(x,y),0),measureStart,readBits,deferred};
  }
  return {parse,specs};
})();
