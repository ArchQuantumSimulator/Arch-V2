# Arch V2

Open **index.html** in a modern browser. The simulator works offline without Python, a server, or a build tool. Keep the folder together when moving it. All inference and sampling run locally in a Web Worker.

Choose an example from the circuit title or open a `.qasm` or `.qasm3` file. Edit the source, use **+** to insert a gate, then press **Run circuit** or Ctrl/⌘ + Enter. The run button becomes **Stop** during execution. Click a diagram gate to find its source. The shot result below the circuit shows the most frequent bitstring, its count and its share of the shots. Drag the Bloch sphere to rotate it and double-click to reset.

During a run, **Circuit** reports completed neural processing stages. **Readout** covers prediction preparation and **Shots** counts the fraction of sampled bits decided across all shots. These percentages describe work and can advance in jumps. The footer shows inference and total worker times. Stop cancels the worker.

## Neural execution

Arch V2 passes the entire circuit to the active model once per run. The worker expands controlled and three-wire gates into primitives and batches identical gate and angle combinations. The checkpoint's learned Fourier bases, GELU layers and gate encoder generate both local predictions and per-token matrices. The operator networks mix groups of eight features per wire with 8×8 and 16×16 matrices. An ordered affine scan reduces the complete sequence onto a register with one hidden row per wire. The four attention blocks in the bundled model use the full register. The same path runs for every width.

The bundled checkpoint is `triple_correction.pt`, epoch 7, step 281. The browser export includes gate synthesis, learned matrix and operator layers, cross-wire attention, the observable head, and the measurement MLP. The browser uses the checkpoint's single scan pass and includes the learned edge bias at every width. The original Python branch register, tensor engines and per-prefix transformer decoder are outside this browser path.

The measurement MLP was trained with two conditional log probabilities as inputs. Arch V2 estimates them from the predicted operators' local X, Y, Z and pair correlation features. The observable head also receives the attention-mixed circuit context. Its correction is weighted by the remaining variance after accounting for local features and the strongest pair response. Earlier measured neighbors contribute to each conditional probability in proportion to their predicted correlations. The worker prepares these scores in one batch, then draws seeded shots from the same predictions.

**These are approximate neural predictions.** A compact readout can miss higher-order interference. For example, the teleportation example predicts the expected target measurement frequencies closely but loses the target's X coherence. Deep circuits may still look nearly uniform. Neither variation between predicted magnitudes nor the gate RMSE establishes fidelity. The model does not calculate complex amplitudes or phases. Orthonormalization applies only to the local predicted gate columns. Choose **Run settings → Raw operators** to use them directly.

There is no browser branch count, gate or circuit-width cutoff. The bundled model's 64 hidden features are shared neural channels. All submitted gates and attention rows participate. Attention work grows quadratically with width. Browser memory, numeric precision, available time and JavaScript array sizes still apply.

## Reading results

- Bitstrings put the first declared wire on the left. The initial state is all zeros. The Bloch display gives the model's local estimates.
- **Shots** counts sampled observations. **Predicted probability** is the product of the conditional probabilities for the word. **Magnitude** is its square root. Different words can each receive one shot and have different predicted magnitudes. Log probabilities and scientific notation keep tiny predictions readable.
- **Indexed predictions** retains all observed results for charting and CSV. Use the chart arrows to page through them. A long word has a numbered bar. Hover or select the bar for the complete bitstring. In **View states → All states**, browse any of the 2ⁿ words by page, type a binary prefix, or paste a complete word. The index uses arbitrary-precision integers and can score zero-shot words from the existing run.
- **Full export** explicitly enumerates all 2ⁿ states for a single CSV. This can exhaust browser memory on large circuits. Indexed lookup avoids materializing the full table.
- The **Classical shots** view groups partial or reordered measurements in classical declaration order. The CSV includes the readout word alongside the quantum basis word.
- **History** stores source and settings for manual runs. Reopening a run uses the active weights. Storage is local to this page. Export QASM, weights and results for durable copies.

## OpenQASM support

The `OPENQASM 2.0;` or `OPENQASM 3.0;` header selects the parser version. Headerless source defaults to 2. The bundled examples include both versions.

```qasm
OPENQASM 3.0;
include "stdgates.inc";
const uint N = 5;
qubit[N] q;
bit[N] c;
h q[0];
for int i in [0:N-2] {
    ctrl @ x q[i], q[i+1];
}
c = measure q;
```

- The circuit subset supports multiple registers, numeric angle expressions, broadcasting, barriers, gate definitions, initial reset, measurements and the built-in gate library. Include files are never fetched or executed.
- Native one- and two-wire names are `id h x y z s sdg t tdg sx sxdg rx ry rz p U cx cy cz ch swap iswap cp crx cry crz rzz rxx ryy`. Additional forms include `u1 u2 u3 ccx cswap` and, in 3.0, `cu` and `gphase`.
- Version 3 adds scalar and array declarations, numeric constants, alias concatenation, closed ranges and index sets, integer loops, measurement assignments, `inv`, integer `pow` and `ctrl` / `negctrl` where a learned controlled decomposition exists. Arithmetic uses JavaScript numbers. Type widths do not emulate hardware overflow.
- A single measured bit can drive `if` / `else` gate branches on other wires. Arch V2 defers measurement by compiling these branches into controlled operations. The diagram and Bloch estimates refer to the circuit before final measurement. Try **Teleportation** and inspect `q[2]`.
- This is a circuit interpreter. Reusing measured wires, general classical programs, runtime loops, arbitrary external includes, hardware timing, pulse calibration and general subroutines are unsupported. The editor reports unsupported executed operations with source lines.

Language references include the OpenQASM 3.0 specifications for [types](https://openqasm.com/versions/3.0/language/types.html), [gates](https://openqasm.com/versions/3.0/language/gates.html) and [classical instructions](https://openqasm.com/versions/3.0/language/classical.html).

## Update the weights

Run these commands **inside this folder** with the training environment (PyTorch ≥ 2.6 and NumPy ≥ 2.0). Use SMQLLM v3 checkpoints from a trusted source.

### Convert an existing checkpoint

```sh
python export_weights.py /path/to/last.pt
```

This version needs the new neural bundle format. Re-export older gate-only files from their .pt checkpoints. In **Weights → Import weights**, select the resulting `last.arch.json` beside the checkpoint. Inspect the training step and gate error, then **Activate weights**. Run the same circuit and seed again. The import validates tensor dimensions, finite values, token order and example predictions before activation. Gate RMSE compares 77 raw predictions with ideal operators. It does not certify circuit fidelity. Use **Undo change** in the same session or **Restore bundled weights** to revert.

To replace the default used by new installations, run `python export_weights.py /path/to/last.pt --bundle` and reload. An activated browser override takes precedence until restored. The original `.pt` stays unchanged. A browser export is inference-only. Resume training from the full `.pt` file.

### Train and export together

```sh
python train.py --out-dir runs/next --resume ../triple_correction.pt --epochs 8 --device cpu
```

The example resumes after epoch 7. The trainer interprets `--epochs` as the **total** target epoch count. For a later run, keep the output directory, pass `--resume auto` and increase that total. Set the trainer's dataset, learning-rate and other options for your experiment. This command illustrates the workflow and makes no assumption about whether more training improves the supplied checkpoint.

`train.py` runs the existing SMQLLM training CLI in a child process. It looks in the parent directory by default. If the projects are separate, pass `--pipeline /path/to/SMQ-Quantum-LLM`. The wrapper writes `runs/next/last.arch.json` after training and changes the bundled default only with `--bundle`. Training updates confined to omitted heads have no effect on the app.

The Arch V2 training adapter in `branches.py` replaces the inherited fixed-width branch update for this process. Every occupied basis word expands through its predicted operator. Paths to identical words add coherently, including cancellation. Exactly zero amplitudes require no storage. Every nonzero result survives, with no top-k or small-magnitude pruning. The legacy checkpoint's branch count still specifies the shapes of unused projection heads for compatibility. Unrestricted training can require exponential memory, especially when constructing the original trainer's overlap matrices. The upstream checkout and its standalone commands stay unchanged.

## Verification

```sh
node tests/engine.test.cjs
python tests/branches_test.py
python tests/compare_checkpoint.py ../triple_correction.pt
```

The Node tests require Node 20+ and include `rcs_100q_20c.qasm`, a 2,048-wire circuit, one-pass execution, weight replacement, probability lookup, both QASM versions, progress, and small-circuit checks against independent dense propagation. The Python tests check expansion beyond 64 training branches, coherent recombination, weak branches and numerical agreement with the corresponding PyTorch layers. For the checkpoint comparison use `--pipeline` when the training project is elsewhere.
