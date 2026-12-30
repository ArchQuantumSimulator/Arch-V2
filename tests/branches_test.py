"""Arch V2 training keeps every occupied word, including weak branches."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from branches import AllBranches


class BranchTests(unittest.TestCase):
    def test_unequal_batch_sizes_and_coherent_recombination(self):
        net = AllBranches()
        psi, w = net.init_spinor_branches(2, 9, "cpu")
        h = torch.tensor([[1, 1, 1, -1, 0, 0, 0, 0.]]).expand(2, -1) / 2**.5
        x = torch.eye(4)[[0, 1, 3, 2]]
        cx = torch.cat([x.flatten(), torch.zeros(16)]).expand(2, -1)
        def step(q, r=-1):
            nonlocal psi, w
            psi, w = net._apply_neural_spinor_step(
                psi, w, None, torch.tensor([[q, r], [0, -1]]), None, h, cx, [True, False])
        for i in range(8):
            step(i)
        step(0, 8)
        self.assertEqual(tuple(w.shape), (2, 256))
        self.assertEqual(w[1].count_nonzero(), 1)
        torch.testing.assert_close(w[0].abs(), torch.full((256,), 1/16))
        torch.testing.assert_close(psi[0, 0], psi[0, 8])
        step(0, 8)
        for i in reversed(range(8)):
            step(i)
        self.assertEqual(tuple(w.shape), (2, 1))
        self.assertEqual(psi[..., 1].count_nonzero(), 0)

    def test_low_weight_outputs_are_kept(self):
        simple = torch.tensor([1., 0, 1e-15, 1, 0, 0, 0, 0])
        words, w = AllBranches._expand(torch.zeros(1, 1, dtype=torch.uint8),
                                       torch.ones(1, dtype=torch.complex64), (0,), simple)
        self.assertEqual(words.tolist(), [[0], [1]])
        self.assertGreater(w[1].abs().item(), 0)


if __name__ == "__main__":
    unittest.main()
