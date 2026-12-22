"""Tests for sync_replica_state / Trainer.sync_replicas: changes made to the master model after the Trainer
created its replicas must reach the replicas on the other devices (plain attributes, not only weights)."""
import unittest

import torch
import torch.nn as nn

from djctools.parallel import make_replicas, sync_replica_state
from djctools.training import Trainer

from test_trainer import SimpleModel, DummyDataLoader


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.q_min = 0.1                       # a loss hyperparameter, as in object condensation
        self.options = {"mode": "a", "k": [1, 2]}
        self.extra = torch.zeros(3)            # tensor stored as a plain attribute: documented as not copied

    def forward(self, x):
        return self.lin(x)


class Outer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Inner()
        self.bn = nn.BatchNorm1d(4)
        self.flag = False

    def forward(self, x):
        return self.bn(self.inner(x))


class TestSyncReplicaState(unittest.TestCase):

    def _replicas(self, n=3):
        torch.manual_seed(0)
        return make_replicas(Outer(), [torch.device("cpu")] * n)

    def test_plain_attributes_reach_all_replicas(self):
        reps = self._replicas()
        master = reps[0]
        master.inner.q_min = 1e-6
        master.flag = True
        master.inner.options = {"mode": "b", "k": [3]}
        for r in reps[1:]:
            self.assertEqual(r.inner.q_min, 0.1, "replicas are independent copies before syncing")
        sync_replica_state(reps)
        for r in reps[1:]:
            self.assertEqual(r.inner.q_min, 1e-6)
            self.assertTrue(r.flag)
            self.assertEqual(r.inner.options, {"mode": "b", "k": [3]})
            self.assertIsNot(r.inner.options, master.inner.options, "copied, not shared")

    def test_weights_and_buffers_still_synced(self):
        reps = self._replicas()
        with torch.no_grad():
            reps[0].inner.lin.weight.add_(1.0)
            reps[0].bn.running_mean.fill_(2.0)
        sync_replica_state(reps)
        for r in reps[1:]:
            self.assertTrue(torch.equal(r.inner.lin.weight, reps[0].inner.lin.weight))
            self.assertTrue(torch.equal(r.bn.running_mean, reps[0].bn.running_mean))

    def test_not_copied(self):
        reps = self._replicas()
        reps[0].inner.extra = torch.ones(3)
        reps[0].eval()
        sync_replica_state(reps)
        for r in reps[1:]:
            self.assertTrue(torch.equal(r.inner.extra, torch.zeros(3)), "tensor attributes are not copied")
            self.assertTrue(r.training, "train/eval mode is left to train()/eval()")
            self.assertIsNot(r.inner.lin, reps[0].inner.lin, "submodules are not replaced")

    def test_single_replica_is_noop(self):
        reps = self._replicas(1)
        sync_replica_state(reps)

    @unittest.skipIf(torch.cuda.device_count() < 2, "fewer than 2 GPUs available, skipping multi GPU test")
    def test_trainer_syncs_at_start_of_train_loop(self):
        """As e2ereco's training scripts do: change a loss hyperparameter on the model after the Trainer exists,
        between epochs. The next train_loop must use it on every GPU."""
        model = SimpleModel()
        trainer = Trainer(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.01), num_gpus=2)
        loader = DummyDataLoader(num_batches=4, batch_size=8)
        trainer.train_loop(loader)
        model.q_min = 1e-6
        self.assertFalse(hasattr(trainer.model_replicas[1], "q_min"), "not on GPU 1 before the next sync")
        trainer.train_loop(loader)
        for r in trainer.model_replicas:
            self.assertEqual(r.q_min, 1e-6)
        model.q_min = 0.5
        trainer.sync_replicas()
        for r in trainer.model_replicas:
            self.assertEqual(r.q_min, 0.5)


if __name__ == "__main__":
    unittest.main()
