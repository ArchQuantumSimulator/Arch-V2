"""Compare the unmodified Arch V2 browser worker with Qiskit's dense Statevector.

Install numpy, qiskit and playwright, then run playwright install chromium.
Run python tests/compare_sv.py --out results from the Arch V2 folder.
"""
import argparse
import base64
import csv
import math
from pathlib import Path

import numpy as np
import qiskit
from playwright.sync_api import sync_playwright
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

ROOT = Path(__file__).resolve().parents[1]
SHOTS = 4096
SEED = 42
PRESETS = ["Phase interference", "Bell pair", "GHZ state", "Grover search",
           "Fourier transform", "Teleportation"]

# Use the exact worker that the Run button uses, with full basis enumeration.
# Packed numeric arrays avoid serializing a million JS objects for 20 qubits.
BROWSER = """async ({source, shots, seed}) => {
  const program = QASM.parse(source);
  if (program.readBits.length && (program.readBits.length !== program.n ||
      program.readBits.some((q,i) => q !== i))) throw Error("Expected full ordered measurement");
  const first = !window.svBench;
  if (first) window.svBench = new Worker(workerURL);
  const result = await new Promise((resolve,reject) => {
    svBench.onerror = e => reject(Error(e.message));
    svBench.onmessage = ({data}) => {
      if (data.error) reject(Error(data.error));
      if (data.result) resolve(data.result);
    };
    svBench.postMessage({program,pack:first ? window.archDefault : null,
      settings:{mode:"learned",readout:"all",shots,seed}});
  });
  const p = new Float64Array(result.rows.length), counts = new Uint32Array(p.length);
  for (let i = 0; i < p.length; i++) {
    const row = result.rows[i];
    if (Number.parseInt(row.bits,2) !== i) throw Error("Basis order mismatch");
    p[i] = row.p;
    counts[i] = row.count;
  }
  const pack = array => new Uint8Array(array.buffer).toBase64();
  return {n:program.n,ops:program.ops.map(({name,params,qs})=>[name,params,qs]),
          p:pack(p),counts:pack(counts)};
}"""


def statevector(n, ops):
    """Apply ideal gates to the full 2**n-vector. Arch puts q[0] on the left."""
    qc = QuantumCircuit(n)
    for name, params, wires in ops:
        getattr(qc, name.lower())(*params, *(n-1-q for q in wires))
    psi = Statevector.from_instruction(qc).data
    assert psi.shape == (2**n,) and psi.dtype == np.complex128
    assert abs(np.vdot(psi, psi).real - 1) < 1e-10
    return psi


def chain(n, end):
    gates = [f"cx q[{i}],q[{i+1}];" for i in range(n-1)]
    tail = ["h q;"] if end == "parity" else [
        *([f"rz(pi/3) q[{n-1}];"] if end == "phase" else []), *reversed(gates), "h q[0];"]
    return "\n".join([f"OPENQASM 3; qubit[{n}] q; h q[0];", *gates, *tail])


def random_circuit(n, cycles, seed):
    """Independent Haar single-qubit rotations and a shuffled CX matching per cycle."""
    rng = np.random.default_rng([n, seed])
    lines = [f"OPENQASM 3; qubit[{n}] q;"]
    for step in range(cycles+1):
        for i in range(n):
            theta = math.acos(1 - 2*rng.random())
            phi, lam = rng.uniform(-math.pi, math.pi, 2)
            lines.append(f"U({theta},{phi},{lam}) q[{i}];")
        if step < cycles:
            order = rng.permutation(n)
            for a, b in zip(order[::2], order[1::2]):
                lines.append(f"cx q[{a}],q[{b}];")
    return "\n".join(lines)


def cases(presets, repeats):
    for name in PRESETS:
        yield name, "", "", presets[name]
    for n, end in [(3, "echo"), (3, "phase"), (3, "parity"), (8, "parity"), (20, "phase")]:
        yield end, "", "", chain(n, end)
    for n in [2, 3, 4, 6, 8, 10, 12]:
        for cycles in [1, 5, 20]:
            for seed in range(repeats):
                yield "random", cycles, seed, random_circuit(n, cycles, seed)
    yield "random", 20, 0, random_circuit(20, 20, 0)


def tv(p, q):
    return float(np.abs(p-q).sum()/2)


def benchmark(page, out, repeats, save):
    page.goto((ROOT/"index.html").resolve().as_uri())
    page.wait_for_selector("#shotResult code")
    presets, label, step = page.evaluate("() => [presets,archDefault.label,archDefault.step]")
    print(f"{label}, step {step}, Qiskit {qiskit.__version__}, {SHOTS} shots, seed {SEED}", flush=True)
    rows = []
    for name, cycles, seed, source in cases(presets, repeats):
        run = page.evaluate(BROWSER, dict(source=source, shots=SHOTS, seed=SEED))
        n = run["n"]
        psi = statevector(n, run["ops"])
        exact = np.abs(psi)**2
        exact /= exact.sum()
        predicted = np.frombuffer(base64.b64decode(run["p"]), "<f8")
        counts = np.frombuffer(base64.b64decode(run["counts"]), "<u4")
        assert predicted.size == counts.size == exact.size
        assert abs(predicted.sum()-1) < 1e-10 and predicted.min() >= 0 and counts.sum() == SHOTS
        # Keep full-distribution error distinct from finite-shot fluctuations.
        observed = counts / SHOTS
        sv_sample = np.random.default_rng(SEED).multinomial(SHOTS, exact) / SHOTS
        worst = int(np.argmax(np.abs(predicted-exact)))
        row = dict(circuit=name, qubits=n, gates=len(run["ops"]), cycles=cycles, seed=seed,
                   tv=tv(predicted, exact), classical_fidelity=float(np.sqrt(predicted*exact).sum()**2),
                   shots_vs_sv_tv=tv(observed, exact), shots_vs_prediction_tv=tv(observed, predicted),
                   sv_shots_vs_sv_tv=tv(sv_sample, exact), uniform_vs_sv_tv=tv(1/exact.size, exact),
                   worst_bits=format(worst, f"0{n}b"), arch_p=float(predicted[worst]),
                   sv_p=float(exact[worst]), max_error=float(abs(predicted[worst]-exact[worst])))
        rows.append(row)
        if save:
            key = f"{len(rows):03}-{name.replace(' ', '_')}-{n}q"
            np.savez_compressed(out/(key+".npz"), statevector=psi, arch=predicted, shots=counts, qasm=source)
        if name != "random" or seed == 0:
            print(f"{name:20} {n:2}q {str(cycles):>2}   TV {row['tv']:.8g}   F {row['classical_fidelity']:.9g}", flush=True)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--save-vectors", action="store_true")
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            rows = benchmark(browser.new_page(), opts.out, opts.repeats, opts.save_vectors)
        finally:
            browser.close()
    write_csv(opts.out/"circuits.csv", rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["circuit"], r["qubits"], r["cycles"]), []).append(r)
    summary = []
    for (name, n, cycles), group in groups.items():
        record = dict(circuit=name, qubits=n, cycles=cycles, runs=len(group))
        for key in ("tv", "classical_fidelity", "shots_vs_sv_tv", "shots_vs_prediction_tv",
                    "sv_shots_vs_sv_tv", "uniform_vs_sv_tv", "max_error"):
            record["mean_"+key] = np.mean([r[key] for r in group])
        summary.append(record)
    write_csv(opts.out/"summary.csv", summary)
    print(f"Compared all outcomes for {len(rows)} circuits.")


if __name__ == "__main__":
    main()
