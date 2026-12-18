"""Validation runs without gradients in the worker threads (issue #8).

Trainer.val_loop enters torch.no_grad() in the calling thread, but the forward pass runs in
ThreadPoolExecutor workers, and grad mode is thread-local. These tests check that validation
records no autograd graph and calls no backward(), that its losses equal those of a
forward pass with gradients, and that training is unchanged.
"""
import unittest

import torch
import torch.optim as optim

from djctools.parallel import val_step_threaded, threaded_local_steps
from djctools.training import Trainer
from djctools.wandb_tools import wandb_wrapper
from test_trainer import SimpleModel, DummyDataLoader


class GradModeModel(SimpleModel):
    """SimpleModel that records torch.is_grad_enabled() at every forward pass."""

    def __init__(self):
        super().__init__()
        self.grad_modes = []

    def forward(self, data):
        self.grad_modes.append(torch.is_grad_enabled())
        return super().forward(data)


class TestValidationNoGrad(unittest.TestCase):

    def _trainer(self, num_gpus):
        torch.manual_seed(0)
        self.model = GradModeModel()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.trainer = Trainer(model=self.model, optimizer=self.optimizer, num_gpus=num_gpus, verbose_level=0)
        wandb_wrapper.activate()

    def _check_val_loop(self, num_gpus):
        self._trainer(num_gpus)
        self.trainer.val_loop(DummyDataLoader(num_batches=6, batch_size=32))
        for r in self.trainer.model_replicas:
            self.assertTrue(r.grad_modes, "the validation forward pass did not run")
            self.assertFalse(any(r.grad_modes), "a validation forward pass ran with grad mode on")
            for name, p in r.named_parameters():
                self.assertIsNone(p.grad, f"parameter {name} has a gradient after validation")

    def test_val_loop_no_grad_cpu(self):
        self._check_val_loop(num_gpus=0)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_val_loop_no_grad_gpu(self):
        self._check_val_loop(num_gpus=1)

    def test_val_losses_unchanged(self):
        """The validation loss equals the loss of the same forward pass with gradients on."""
        self._trainer(num_gpus=0)
        for r in self.trainer.model_replicas:
            r.eval()
        batches = self.trainer.send_batches_to_device(
            [next(iter(DummyDataLoader(num_batches=1, batch_size=32)))])
        with_grad = threaded_local_steps(self.trainer.model_replicas, batches, self.trainer.devices)
        without = val_step_threaded(self.trainer.model_replicas, batches, self.trainer.devices)
        self.assertAlmostEqual(with_grad[0].loss_value, without[0].loss_value, places=6)

    def test_training_unchanged(self):
        """Training still runs with grad mode on, computes gradients and updates the weights."""
        self._trainer(num_gpus=0)
        before = [p.detach().clone() for p in self.trainer.model_replicas[0].parameters()]
        self.trainer.train_loop(DummyDataLoader(num_batches=5, batch_size=32))
        r = self.trainer.model_replicas[0]
        self.assertTrue(r.grad_modes and all(r.grad_modes), "a training forward pass ran with grad mode off")
        after = list(r.parameters())
        self.assertTrue(any(not torch.equal(b, a.detach()) for b, a in zip(before, after)),
                        "training did not change the weights")


if __name__ == "__main__":
    unittest.main()
