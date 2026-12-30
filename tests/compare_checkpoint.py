"""Optional end-to-end export check with a training checkout, PyTorch and Node."""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from export_weights import GATES, compile_weights  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--pipeline", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    sys.path.insert(0, str(args.pipeline.resolve()))
    from _smq_bootstrap import local_package

    smq = importlib.import_module(local_package(args.pipeline / "smq_llm.py"))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tok = smq.CircuitTokenizer.from_dict(ck["tokenizer"])
    cfg = smq.ModelConfig(**ck["model_config"])
    model = smq.QuantumLLM(cfg, id_to_token=tok.id_to_token)
    model.load_state_dict(ck["model"])
    model.eval()
    pack = compile_weights(ck["model"], cfg.n_angle_freqs, ck["progress"], args.checkpoint.name)
    cases = []
    for name in GATES[0] + GATES[1]:
        arity, angles = smq.GATE_SPECS[name]
        for a in ([-2.82, -.1, 0, .62, 2.74] if angles else [0]):
            cases.append([name, [a, .32, -.53][:angles], arity])
    sequence = [("H", [0]), ("CX", [0, 2]), ("RY", [2]), ("CY", [2, 1]), ("U", [1])]
    steps = [[next(i for i, (name, _, _) in enumerate(cases) if name == gate), qs]
             for gate, qs in sequence]
    inputs = json.dumps({"pack": pack, "cases": cases, "steps": steps})
    js = (ROOT / "src/model.js").read_text() + """
const {pack, cases, steps} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const model = createModel(pack);
const ops = steps.map(([i,qs]) => ({name:cases[i][0],params:cases[i][1],qs}));
const batch = model.encodeBatch(ops);
const h = model.scan(3,ops,batch,()=>{});
const before = [...h];
model.mix(h,ops,batch);
const b4 = [[.1,.2,.3,.4],[0,.4,.2,.8],[0,0,0,0]];
const obs = model.observables(h,b4).map(row => [...row]);
const read = [{q:1,p:.27}];
model.readout(h,read);
const trace = steps.map((_,i) => {
  const gate = batch.tokens[batch.ids[i]];
  return [[...gate.embedding],[...gate.matrix]];
});
console.log(JSON.stringify([cases.map(([name, p]) => Array.from(model.predict(name,p))), trace,before,[...h],b4,obs,read[0].p]));
"""
    results = subprocess.check_output(["node", "-e", js], text=True, input=inputs)
    js_predictions, trace, hidden, mixed, b4, obs, prob = json.loads(results)
    ids = torch.tensor([tok.token_to_id[name] for name, _, _ in cases])
    angles = torch.tensor([p + [0.] * (3 - len(p)) for _, p, _ in cases])
    with torch.no_grad():
        embeddings, single, pair = model.synthesize_gates(ids, angles)
    errors = []
    for i, (_, _, arity) in enumerate(cases):
        expected = (single if arity == 1 else pair)[i]
        actual = torch.tensor(js_predictions[i], dtype=torch.float64)
        torch.testing.assert_close(actual, expected.double(), rtol=1e-5, atol=2e-6)
        errors.append((actual - expected).abs().max().item())
    print(f"{len(cases)} predictions, maximum absolute difference {max(errors):.3g}")
    errors.clear()
    with torch.no_grad():
        inputs, wires = [], []
        for (i, qs), js_step in zip(steps, trace):
            g = embeddings[i:i+1]
            inputs.append(g)
            wires.append(qs if len(qs) == 2 else [qs[0], -1])
            matrix = (model.mat_1q if len(qs) == 1 else model.mat_2q)(g)
            for actual, expected in zip(js_step, [g.flatten(), matrix.flatten()]):
                a = torch.tensor(actual, dtype=torch.float64)
                torch.testing.assert_close(a, expected.double(), rtol=2e-5, atol=3e-6)
                errors.append((a-expected).abs().max().item())
        h, _ = model._parallel_scan_chunk(
            model.init_state(1, 3, "cpu"), torch.tensor([wires]), torch.stack(inputs, 1)
        )
        initial = h.flatten()
        bias = model._build_entanglement_bias(
            3, torch.tensor([wires]), torch.stack(inputs, 1), None, torch.ones(1, 3, dtype=torch.bool)
        )
        module = importlib.import_module(smq.__name__ + ".model")
        h = h + torch.tanh(model.pos_scale) * module.qubit_pos_encoding(3, cfg.d_model, "cpu")
        for layer in model.final_mixers:
            h = layer(h, attn_mask=bias)
        delta = torch.tanh(model.obs_residual_scale) * model.obs_head(torch.cat((h[0],torch.tensor(b4)), -1))
        logp = torch.tensor([.27, .73]).log()
        residual = model.readout_mlp(torch.cat((h[0, 1], logp)))
        p = torch.softmax(logp + torch.tanh(model.neural_readout_scale) * residual, -1)[0]
        for actual, expected in [(hidden, initial), (mixed, h.flatten()), (obs, delta), (prob, p)]:
            a = torch.tensor(actual, dtype=torch.float64)
            torch.testing.assert_close(a, expected.double(), rtol=2e-5, atol=3e-6)
            errors.append((a-expected).abs().max().item())
    print(f"{len(steps)} gates in one scan, attention, observable and readout layers, maximum absolute difference {max(errors):.3g}")


if __name__ == "__main__":
    main()
