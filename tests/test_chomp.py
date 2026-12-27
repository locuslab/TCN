import unittest

import torch

from TCN.tcn import Chomp1d, TemporalConvNet


class ChompTest(unittest.TestCase):
    def test_zero_and_positive_chomp(self):
        x = torch.arange(36).view(2, 3, 6).transpose(1, 2)
        for n in (0, 1, 3):
            y = Chomp1d(n)(x)
            self.assertTrue(torch.equal(y, x[:, :, :3 - n]))
            self.assertTrue(y.is_contiguous())

    def test_unit_kernel_preserves_time_axis(self):
        net = TemporalConvNet(2, [3, 3], kernel_size=1, dropout=0.)
        x = torch.randn(2, 2, 7, requires_grad=True)
        y = net(x)
        self.assertEqual(y.shape, (2, 3, 7))
        y[:, :, -1].sum().backward()
        self.assertTrue(torch.equal(x.grad[:, :, :-1], torch.zeros_like(x[:, :, :-1])))
