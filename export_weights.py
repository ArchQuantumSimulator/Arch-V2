"""Compile SMQLLM's gate, recurrent matrix and readout layers for Arch V2."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

# In smq_llm_ckpt_v3 the tokenizer stores only max_qubits and extra gates.
# Built-ins have fixed IDs. CCX, CSWAP and all dynamic tokens follow these.
CKPT_FORMAT = "smq_llm_ckpt_v3"
FIRST_GATE = 6
GATES = (
    "ID H X Y Z S SDG T TDG SX SXDG RX RY RZ P U".split(),
    "CX CY CZ CH SWAP ISWAP CP CRX CRY CRZ RZZ RXX RYY".split(),
)


def _pack(tensor):
    a = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite network weights")
    return base64.b64encode(a.tobytes()).decode("ascii")


@torch.no_grad()
def compile_weights(state, frequencies, progress, label):
    """Both operator heads feed gate_enc, including for single-wire gates."""
    dim = state["tok_emb.weight"].shape[1]
    width = state["neural_u1.0.bias"].numel()
    features = 6 * frequencies + 7
    gates = GATES[0] + GATES[1]
    ids = slice(FIRST_GATE, FIRST_GATE + len(gates))
    token = F.layer_norm(
        state["tok_emb.weight"][ids].double(), (dim,),
        state["ln_g.weight"].double(), state["ln_g.bias"].double(),
    )
    network = {"tokens": _pack(token)}
    heads = state["edge_bias_proj.bias"].numel()
    mixers = sum(k.startswith("final_mixers.") and k.endswith(".qkv.weight") for k in state)
    blocks = sum(k.startswith("readout_blocks.") and k.endswith(".qkv.weight") for k in state)
    if not blocks:
        raise ValueError("This checkpoint lacks the causal measurement decoder")
    if "branch_w_head.2.bias" not in state or "spinor_head.2.bias" not in state:
        raise ValueError("This checkpoint lacks the neural readout projection")
    components = state["branch_w_head.2.bias"].numel() // 2
    if not components:
        raise ValueError("The neural readout projection is empty")
    for key, size in [("ket0_state", dim), ("pos_scale", 1), ("neural_readout_scale", 1),
                      ("obs_residual_scale", 1), ("bit_bos", dim), ("bit_emb.weight", 2*dim),
                      ("causal_readout_scale", 1)]:
        if state[key].numel() != size:
            raise ValueError(f"Incompatible {key}")
        network[key] = _pack(state[key])

    layers = {
        "gate_enc.0": (width, dim + features + 40), "gate_enc.2": (dim, width),
        "gate_enc.3": (dim,), "ln_h": (dim,),
        "mat_1q": (64, dim), "mat_2q": (256, dim),
        "op_1q.0": (width, 3*dim), "op_1q.2": (2*dim, width),
        "op_2q.0": (width, 5*dim), "op_2q.2": (4*dim, width),
        "ln_spinor": (dim,),
        "spinor_head.0": (width, dim), "spinor_head.2": (4*components, width),
        "branch_w_head.0": (width, dim), "branch_w_head.2": (2*components, width),
        "readout_mlp.0": (dim+2,), "readout_mlp.1": (width, dim+2),
        "readout_mlp.3": (2, width),
        "branch_in_proj": (dim, 2), "readout_norm": (dim,), "readout_head": (2, dim),
        "obs_head.0": (dim+4,), "obs_head.1": (width, dim+4), "obs_head.3": (8, width),
        "edge_bias_proj": (heads, dim),
    }
    for i in range(mixers):
        prefix = f"final_mixers.{i}."
        for key, shape in [("ln1", (dim,)), ("ln2", (dim,)), ("qkv", (3*dim, dim)),
                           ("proj", (dim, dim)), ("fc1", (width, dim)), ("fc2", (dim, width))]:
            layers[prefix+key] = shape
    for i in range(blocks):
        prefix = f"readout_blocks.{i}."
        for key in ("ln1", "ln_s", "ln_cross", "ln2"):
            layers[prefix+key] = (dim,)
        for key, shape in [("qkv", (3*dim, dim)), ("proj", (dim, dim)),
                           ("cq", (dim, dim)), ("ckv", (2*dim, dim)), ("cproj", (dim, dim)),
                           ("fc1", (width, dim)), ("fc2", (dim, width))]:
            layers[prefix+key] = shape
    for key, shape in layers.items():
        w = state[key+".weight"]
        b = (w.new_zeros(shape[0]) if key.endswith((".qkv", ".proj", ".cq", ".ckv", ".cproj"))
             else state[key+".bias"])
        if w.shape != shape or b.shape != (shape[0],):
            raise ValueError(f"Incompatible layer {key}")
        network[key] = {"weight": _pack(w), "bias": _pack(b)}
    result = {
        "format": "arch-v2-neural-4",
        "label": label[:120],
        "epoch": int(progress.get("epoch", 0)),
        "step": int(progress.get("global_step", 0)),
        "frequencies": frequencies,
        "width": width,
        "dim": dim,
        "attentionHeads": heads,
        "mixers": mixers,
        "readoutBlocks": blocks,
        "components": components,
        "network": network,
        "heads": [],
    }
    for arity in (1, 2):
        outputs = 2 * 4**arity
        net = f"neural_u{arity}"
        first = state[net + ".0.weight"]
        second = state[net + ".2.weight"]
        basis = state[f"u{arity}_basis.weight"][ids]
        offset = state[net + ".2.bias"]
        if (first.shape != (width, dim + features) or second.shape != (outputs, width)
                or basis.shape != (len(gates), features * outputs) or offset.shape != (outputs,)):
            raise ValueError(f"Incompatible {arity}-qubit gate head")
        bias = F.linear(token, first[:, :dim].double(), state[net + ".0.bias"].double())
        result["heads"].append({
            "gates": gates,
            "basis": _pack(basis),
            "bias": _pack(bias),
            "angle": _pack(first[:, dim:]),
            "output": _pack(second),
            "offset": _pack(offset),
        })
    return result


def write_weights(path, weights):
    """Publish a JSON import or a bundled script atomically, including on resume."""
    path = Path(path)
    if path.suffix not in (".json", ".js"):
        raise ValueError("Use .json for browser import or .js for the bundled default")
    data = json.dumps(weights, separators=(",", ":"), allow_nan=False)
    if path.suffix == ".js":
        data = "// Generated by export_weights.py\nwindow.archDefault = " + data + ";"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w")
    try:
        with tmp:
            tmp.write(data + "\n")
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def export_checkpoint(checkpoint, output):
    # Never fall back to unrestricted pickle when converting a checkpoint.
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck.get("format") != CKPT_FORMAT:
        raise ValueError(f"Expected a {CKPT_FORMAT} checkpoint")
    cfg = ck["model_config"]
    if (cfg["angle_id"], cfg["m0_id"], cfg["m1_id"]) != (5, 3, 4):
        raise ValueError("Incompatible tokenizer layout")
    weights = compile_weights(
        ck["model"], cfg["n_angle_freqs"], ck.get("progress", {}), checkpoint.name,
    )
    write_weights(output, weights)
    print(f"Arch V2 neural weights saved to {output} (step {weights['step']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="SMQLLM v3 .pt file")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("-o", "--output", type=Path, help="default: <checkpoint>.arch.json")
    dest.add_argument("--bundle", action="store_true", help="replace this app's weights.js")
    args = parser.parse_args()
    target = (Path(__file__).with_name("weights.js") if args.bundle else
              args.output or args.checkpoint.with_suffix(".arch.json"))
    export_checkpoint(args.checkpoint, target)
