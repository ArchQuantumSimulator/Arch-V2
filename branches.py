"""Branch expansion for Arch V2 training with a stock SMQLLM checkout."""

from importlib import import_module
from pathlib import Path
import sys

import torch


class AllBranches:
    """Replace the trainer's top-k spinor update without changing weight shapes.

    One slot represents a distinct, occupied basis word. Apply the network's
    complex operator to all occupied words, adding amplitudes for identical
    outputs before squaring. No beam width, magnitude threshold or integer
    encoding of the full register is needed.
    """

    def init_spinor_branches(self, batch_size, n_qubits, device):
        state = torch.zeros(batch_size, n_qubits, 1, 2, device=device, dtype=torch.complex64)
        state[..., 0] = 1
        return state, torch.ones(batch_size, 1, device=device, dtype=state.dtype)

    @staticmethod
    def _expand(words, weights, wires, operator):
        size = 2 ** len(wires)
        matrix = torch.view_as_complex(
            operator.float().reshape(2, size, size).permute(1, 2, 0).contiguous()
        )
        columns = words[:, wires[0]].long()
        if len(wires) == 2:
            columns = 2 * columns + words[:, wires[1]].long()
        transitions = matrix[:, columns].T * weights[:, None]
        parent, target = torch.nonzero(transitions, as_tuple=True)
        next_words = words[parent]
        for i, q in enumerate(reversed(wires)):
            next_words[:, q] = ((target >> i) & 1).to(words.dtype)
        unique, slots = torch.unique(next_words, dim=0, return_inverse=True)
        merged = weights.new_zeros(len(unique))
        merged.index_add_(0, slots, transitions[parent, target])
        occupied = merged != 0
        merged = merged[occupied]
        norm = torch.linalg.vector_norm(merged)
        if not torch.isfinite(norm) or norm == 0:
            raise RuntimeError("The learned gate produced an invalid training state.")
        return unique[occupied], merged / norm

    @torch.no_grad()
    def _apply_neural_spinor_step(
        self, psi, w_b, h_step, qubits_t, gate_emb_t, u1_t, u2_t, act_t, q_pair_cpu=None,
    ):
        batch = []
        for i, (q, r) in enumerate(qubits_t.tolist()):
            keep = w_b[i] != 0
            words = psi[i, :, :, 1].real.T[keep].to(torch.uint8)
            weights = w_b[i, keep]
            if q >= 0 and act_t[i]:
                pair = r >= 0 and r != q
                words, weights = self._expand(
                    words, weights, (q, r) if pair else (q,), u2_t[i] if pair else u1_t[i]
                )
            batch.append((words, weights))
        width = max(len(weights) for _, weights in batch)
        state = psi.new_zeros(psi.size(0), psi.size(1), width, 2)
        mass = w_b.new_zeros(len(batch), width)
        for i, (words, weights) in enumerate(batch):
            state[i, :, :len(words), 1] = words.T
            mass[i, :len(weights)] = weights
        state[..., 0] = 1 - state[..., 1]
        return state, mass


def train(pipeline, options):
    """Install the training model in this child process only."""
    sys.path.insert(0, str(pipeline))
    from _smq_bootstrap import local_package

    package = local_package(pipeline / "smq_llm.py")
    trainer = import_module(package + ".training")

    class TrainingModel(AllBranches, trainer.QuantumLLM):
        pass

    trainer.QuantumLLM = TrainingModel
    sys.argv = [str(pipeline / "smq_llm.py"), "train", *options]
    import_module(package + ".cli").main()


if __name__ == "__main__":
    train(Path(sys.argv[1]).resolve(), sys.argv[2:])
