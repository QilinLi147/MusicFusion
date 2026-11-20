"""CPU-only regression tests; runnable with unittest or pytest.

Direct invocation:
    python tests/test_redesign_modules.py
"""

from __future__ import annotations

import pathlib
import sys
import unittest

import torch
import torch.nn as nn


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from lib.redesign_modules import (  # noqa: E402
    ProtoAlign,
    ReliaPseudo,
    TriDistill,
    freeze_bn_running_stats,
)


class ProtoAlignTests(unittest.TestCase):
    def test_buffer_fp32_detached_and_absent_class_is_untouched(self) -> None:
        module = ProtoAlign(num_classes=3, feature_dim=2, momentum=0.9)
        self.assertNotIn("prototypes", dict(module.named_parameters()))
        self.assertIn("prototypes", dict(module.named_buffers()))
        self.assertIn("update_count", dict(module.named_buffers()))
        self.assertEqual(module.prototypes.dtype, torch.float32)
        self.assertIn("update_count", module.state_dict())
        before_absent = module.prototypes[2].clone()

        fusion = torch.tensor(
            [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]], requires_grad=True
        )
        labels = torch.tensor([0, 0, 1])
        updates = module.update(fusion, labels)

        self.assertEqual(updates, 2)
        self.assertTrue(torch.equal(before_absent, module.prototypes[2]))
        self.assertFalse(bool(module.prototype_initialized[2]))
        self.assertTrue(bool(module.prototype_initialized[0]))
        self.assertTrue(bool(module.prototype_initialized[1]))
        self.assertTrue(
            torch.equal(module.update_count, torch.tensor([1, 1, 0]))
        )
        self.assertIsNone(module.prototypes.grad)
        self.assertTrue(
            torch.allclose(
                module.prototypes[:2].norm(dim=1),
                torch.ones(2),
                atol=1e-6,
            )
        )
        stats = module.diagnostics(torch.zeros(3, dtype=torch.long))
        self.assertEqual(float(stats["pa_epoch_absent_classes"]), 1.0)
        self.assertEqual(float(stats["pa_interclass_pairs"]), 1.0)
        self.assertAlmostEqual(float(stats["pa_prototype_norm_mean"]), 1.0)
        self.assertTrue(all(not value.requires_grad for value in stats.values()))

    def test_update_count_changes_only_after_finite_successful_commit(self) -> None:
        module = ProtoAlign(num_classes=2, feature_dim=2)
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1])
        before_state = {
            key: value.clone() for key, value in module.state_dict().items()
        }

        self.assertEqual(
            module.update(features, labels, step_succeeded=False), 0
        )
        for key, before in before_state.items():
            self.assertTrue(torch.equal(module.state_dict()[key], before))

        nonfinite = features.clone()
        nonfinite[1, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            module.update(nonfinite, labels)
        for key, before in before_state.items():
            self.assertTrue(torch.equal(module.state_dict()[key], before))

    def test_disabled_is_exact_zero_and_state_identity(self) -> None:
        module = ProtoAlign(
            num_classes=2, feature_dim=3, enabled=False
        )
        features = {
            name: torch.randn(2, 3, requires_grad=True)
            for name in ("mel", "coch", "fusion")
        }
        before = {
            key: value.clone() for key, value in module.state_dict().items()
        }
        loss, stats = module(features, torch.tensor([0, 1]))
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(all(float(value) == 0.0 for value in stats.values()))
        loss.backward()
        for tensor in features.values():
            self.assertTrue(torch.equal(tensor.grad, torch.zeros_like(tensor)))
        self.assertEqual(
            module.update(features["fusion"], torch.tensor([0, 1])), 0
        )
        for key, value in before.items():
            self.assertTrue(torch.equal(module.state_dict()[key], value))

    def test_global_and_class_balanced_losses_share_atoms(self) -> None:
        torch.manual_seed(1)
        module = ProtoAlign(num_classes=2, feature_dim=4)
        module.update(
            torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]]),
            torch.tensor([0, 1]),
        )
        features = {
            "mel": torch.randn(5, 4, requires_grad=True),
            "coch": torch.randn(5, 4, requires_grad=True),
            "fusion": torch.randn(5, 4, requires_grad=True),
        }
        labels = torch.tensor([0, 0, 0, 0, 1])
        loss, stats = module(features, labels)
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.allclose(stats["pa_gdd"], stats["pa_lsd"]))
        self.assertTrue(
            torch.allclose(
                loss.detach(),
                0.5 * (stats["pa_gdd"] + stats["pa_lsd"]),
            )
        )
        loss.backward()
        for tensor in features.values():
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertIsNone(module.prototypes.grad)


class ReliaPseudoTests(unittest.TestCase):
    @staticmethod
    def _module() -> ReliaPseudo:
        module = ReliaPseudo(
            num_samples=4,
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=4,
            ema_momentum=0.5,
            safety_floor=0.6,
            min_coverage=1.0,
            max_coverage=1.0,
            warmup_epochs=0,
        )
        module.initialize(
            torch.arange(4),
            torch.tensor(
                [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]]
            ),
        )
        return module

    def test_zero_mask_has_finite_zero_loss_and_commit_is_transactional(self) -> None:
        module = self._module()
        module.begin_epoch(0)
        indices = torch.tensor([0, 1])
        probs = torch.tensor([[0.85, 0.15], [0.75, 0.25]])
        logits2 = torch.randn(2, 2, requires_grad=True)
        before = module.ema_probs.clone()

        loss, stats = module(
            logits2, torch.tensor([0, 0]), indices, probs, epoch=0
        )
        self.assertEqual(float(stats["rp_selected"]), 0.0)
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(torch.equal(before, module.ema_probs))
        loss.backward()
        self.assertTrue(torch.equal(logits2.grad, torch.zeros_like(logits2)))

        committed = module.commit(indices, probs, step_succeeded=False)
        self.assertFalse(committed)
        self.assertTrue(torch.equal(before, module.ema_probs))
        self.assertTrue(
            torch.equal(module.last_confidence, torch.zeros_like(module.last_confidence))
        )
        self.assertTrue(
            torch.equal(module.last_stability, torch.zeros_like(module.last_stability))
        )

    def test_old_state_is_used_then_successful_commit_updates_and_normalizes(self) -> None:
        module = self._module()
        module.begin_epoch(1)
        module.epoch_mask[:] = torch.tensor([True, False, False, False])
        indices = torch.tensor([0, 1])
        labels = torch.tensor([0, 0])
        probs = torch.tensor([[0.7, 0.3], [0.6, 0.4]])
        logits2 = torch.zeros(2, 2, requires_grad=True)
        old = module.ema_probs[indices].clone()

        loss, stats = module(logits2, labels, indices, probs, epoch=1)
        self.assertEqual(float(stats["rp_selected"]), 1.0)
        self.assertGreater(float(loss), 0.0)
        self.assertTrue(torch.equal(old, module.ema_probs[indices]))
        loss.backward()
        self.assertTrue(torch.isfinite(logits2.grad).all())

        self.assertTrue(module.commit(indices, probs))
        expected = 0.5 * old + 0.5 * probs
        expected = expected / expected.sum(dim=1, keepdim=True)
        self.assertTrue(
            torch.allclose(module.ema_probs[indices], expected, atol=1e-7)
        )
        self.assertTrue(
            torch.allclose(
                module.ema_probs[indices].sum(dim=1), torch.ones(2)
            )
        )
        self.assertTrue(
            torch.allclose(module.last_confidence[indices], old.max(dim=1).values)
        )
        self.assertTrue(bool((module.last_stability[indices] > 0).all()))
        self.assertIn("last_confidence", module.state_dict())
        self.assertIn("last_stability", module.state_dict())

    def test_finalize_epoch_uses_class_prior_cap_and_safety_floor(self) -> None:
        module = self._module()
        module.begin_epoch(0)
        # Produce committed per-sample reliability.  Samples 0/2 are strongest.
        probs = torch.tensor(
            [[0.9, 0.1], [0.55, 0.45], [0.1, 0.9], [0.45, 0.55]]
        )
        for sample_id in range(4):
            ids = torch.tensor([sample_id])
            logits2 = torch.zeros(1, 2, requires_grad=True)
            loss, _ = module(
                logits2,
                torch.tensor([0 if sample_id < 2 else 1]),
                ids,
                probs[sample_id : sample_id + 1],
                epoch=0,
            )
            self.assertTrue(torch.isfinite(loss))
            module.commit(ids, probs[sample_id : sample_id + 1])
        stats = module.finalize_epoch(0)

        # rho=1 and prior=.5/.5 permits at most two per pseudo class, but the
        # fixed reliability floor means low-quality candidates need not fill it.
        self.assertLessEqual(int(stats["rp_next_selected_class_0"]), 2)
        self.assertLessEqual(int(stats["rp_next_selected_class_1"]), 2)
        selected_ids = torch.nonzero(module.epoch_mask).flatten()
        self.assertTrue(
            bool(
                (
                    module.last_reliability[selected_ids]
                    >= module.safety_floor
                ).all()
            )
        )

    def test_budget_uses_fixed_training_size_not_id_address_space(self) -> None:
        module = ReliaPseudo(
            num_samples=8,  # ids 4..7 represent held-out examples.
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=3,
            training_size=4,
            safety_floor=0.0,
            min_coverage=0.5,
            max_coverage=0.5,
            warmup_epochs=0,
        )
        train_ids = torch.arange(4)
        probs = torch.tensor(
            [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]]
        )
        module.initialize(train_ids, probs)
        module.begin_epoch(0)
        for sample_id in train_ids.tolist():
            ids = torch.tensor([sample_id])
            loss, _ = module(
                torch.zeros(1, 2, requires_grad=True),
                torch.tensor([0 if sample_id < 2 else 1]),
                ids,
                probs[sample_id : sample_id + 1],
                epoch=0,
            )
            self.assertTrue(torch.isfinite(loss))
            module.commit(ids, probs[sample_id : sample_id + 1])
        stats = module.finalize_epoch(0)

        # rho=.5 over four seen training samples => K=2 => one per class.
        self.assertEqual(int(stats["rp_epoch_seen"]), 4)
        self.assertEqual(int(stats["rp_next_selected"]), 2)
        self.assertEqual(int(stats["rp_next_selected_class_0"]), 1)
        self.assertEqual(int(stats["rp_next_selected_class_1"]), 1)
        self.assertAlmostEqual(float(stats["rp_next_coverage"]), 0.5)
        self.assertAlmostEqual(float(stats["rp_next_coverage_class_0"]), 0.5)
        self.assertAlmostEqual(float(stats["rp_next_coverage_class_1"]), 0.5)
        self.assertFalse(bool(module.epoch_mask[4:].any()))

    def test_linear_default_and_cosine_coverage_schedules(self) -> None:
        common = dict(
            num_samples=4,
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=6,
            min_coverage=0.0,
            max_coverage=1.0,
            warmup_epochs=0,
        )
        default = ReliaPseudo(**common)
        linear = ReliaPseudo(**common, coverage_schedule="linear")
        cosine = ReliaPseudo(**common, coverage_schedule="cosine")

        for epoch in range(6):
            self.assertAlmostEqual(
                default.coverage_for_epoch(epoch),
                linear.coverage_for_epoch(epoch),
            )
        self.assertAlmostEqual(linear.coverage_for_epoch(2), 0.25)
        self.assertAlmostEqual(
            cosine.coverage_for_epoch(2),
            0.5 * (1.0 - torch.cos(torch.tensor(torch.pi / 4)).item()),
            places=6,
        )
        self.assertAlmostEqual(cosine.coverage_for_epoch(1), 0.0)
        self.assertAlmostEqual(cosine.coverage_for_epoch(5), 1.0)

    def test_soft_hard_and_oracle_target_controls_share_mask_and_weight(self) -> None:
        losses = {}
        stats_by_mode = {}
        for mode in ("soft", "hard", "oracle"):
            module = ReliaPseudo(
                num_samples=1,
                num_classes=2,
                class_prior=[0.5, 0.5],
                total_epochs=2,
                ema_momentum=0.5,
                safety_floor=0.0,
                min_coverage=1.0,
                max_coverage=1.0,
                warmup_epochs=0,
                target_mode=mode,
            )
            old_probs = torch.tensor([[0.8, 0.2]])
            module.initialize(torch.tensor([0]), old_probs)
            module.begin_epoch(1)
            module.epoch_mask[0] = True
            loss, stats = module(
                torch.tensor([[2.0, 0.0]], requires_grad=True),
                torch.tensor([1]),
                torch.tensor([0]),
                old_probs,
                epoch=1,
            )
            losses[mode] = float(loss)
            stats_by_mode[mode] = stats
            module.commit(torch.tensor([0]), old_probs)

        self.assertEqual(ReliaPseudo(
            num_samples=1,
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=1,
        ).target_mode, "soft")
        for stats in stats_by_mode.values():
            self.assertEqual(float(stats["rp_selected"]), 1.0)
            self.assertAlmostEqual(float(stats["rp_reliability_mean"]), 0.8)
        self.assertLess(losses["hard"], losses["soft"])
        self.assertLess(losses["soft"], losses["oracle"])

    def test_soft_target_ema_weight_is_bounded_and_annotation_preserving(self) -> None:
        common = dict(
            num_samples=1,
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=2,
            ema_momentum=0.5,
            safety_floor=0.0,
            min_coverage=1.0,
            max_coverage=1.0,
            warmup_epochs=0,
            target_mode="soft",
        )
        with self.assertRaises(ValueError):
            ReliaPseudo(**common, soft_ema_weight=-0.01)
        with self.assertRaises(ValueError):
            ReliaPseudo(**common, soft_ema_weight=0.51)

        losses = {}
        old_probs = torch.tensor([[0.8, 0.2]])
        for ema_weight in (0.0, 0.25, 0.5):
            module = ReliaPseudo(**common, soft_ema_weight=ema_weight)
            module.initialize(torch.tensor([0]), old_probs)
            module.begin_epoch(1)
            module.epoch_mask[0] = True
            loss, _ = module(
                torch.tensor([[2.0, 0.0]], requires_grad=True),
                torch.tensor([1]),
                torch.tensor([0]),
                old_probs,
                epoch=1,
            )
            losses[ema_weight] = float(loss)
            module.commit(torch.tensor([0]), old_probs)

        self.assertGreater(losses[0.0], losses[0.25])
        self.assertGreater(losses[0.25], losses[0.5])

    def test_consistency_target_is_detached_and_matches_weighted_kl(self) -> None:
        module = ReliaPseudo(
            num_samples=1,
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=2,
            ema_momentum=0.5,
            safety_floor=0.0,
            min_coverage=1.0,
            max_coverage=1.0,
            warmup_epochs=0,
            target_mode="consistency",
        )
        old_probs = torch.tensor([[0.8, 0.2]])
        module.initialize(torch.tensor([0]), old_probs)
        module.begin_epoch(1)
        module.epoch_mask[0] = True
        student_logits = torch.zeros(1, 2, requires_grad=True)
        teacher_probs = torch.tensor(
            [[0.7, 0.3]], requires_grad=True
        )

        loss, stats = module(
            student_logits,
            torch.tensor([1]),
            torch.tensor([0]),
            old_probs,
            epoch=1,
            first_fusion_probs=teacher_probs,
        )
        expected_kl = (
            teacher_probs.detach()
            * (
                teacher_probs.detach().log()
                - torch.log(torch.tensor([[0.5, 0.5]]))
            )
        ).sum()
        self.assertAlmostEqual(float(loss), 0.8 * float(expected_kl), places=6)
        self.assertEqual(float(stats["rp_selected"]), 1.0)
        loss.backward()
        self.assertIsNone(teacher_probs.grad)
        self.assertIsNotNone(student_logits.grad)
        self.assertTrue(torch.isfinite(student_logits.grad).all())
        module.commit(torch.tensor([0]), old_probs)

        missing = ReliaPseudo(
            num_samples=1,
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=2,
            warmup_epochs=0,
            target_mode="consistency",
        )
        missing.initialize(torch.tensor([0]), old_probs)
        missing.begin_epoch(1)
        missing.epoch_mask[0] = True
        with self.assertRaisesRegex(ValueError, "first_fusion_probs"):
            missing(
                torch.zeros(1, 2),
                torch.tensor([0]),
                torch.tensor([0]),
                old_probs,
                epoch=1,
            )

    def test_agreement_consistency_excludes_cross_view_class_mismatch(self) -> None:
        module = ReliaPseudo(
            num_samples=1,
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=2,
            ema_momentum=0.5,
            safety_floor=0.0,
            min_coverage=1.0,
            max_coverage=1.0,
            warmup_epochs=0,
            target_mode="agreement_consistency",
        )
        old_probs = torch.tensor([[0.8, 0.2]])
        module.initialize(torch.tensor([0]), old_probs)
        module.begin_epoch(1)
        module.epoch_mask[0] = True
        student_logits = torch.zeros(1, 2, requires_grad=True)

        loss, stats = module(
            student_logits,
            torch.tensor([0]),
            torch.tensor([0]),
            old_probs,
            epoch=1,
            first_fusion_probs=torch.tensor([[0.3, 0.7]]),
        )
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(float(stats["rp_selected"]), 0.0)
        self.assertEqual(float(stats["rp_teacher_agreement_mean"]), 0.0)
        loss.backward()
        self.assertTrue(
            torch.equal(student_logits.grad, torch.zeros_like(student_logits))
        )
        module.commit(torch.tensor([0]), old_probs)

    def test_disabled_is_exact_zero_and_state_identity(self) -> None:
        module = ReliaPseudo(
            num_samples=2,
            num_classes=2,
            class_prior=[0.5, 0.5],
            total_epochs=2,
            enabled=False,
        )
        before = {
            key: value.clone() for key, value in module.state_dict().items()
        }
        logits = torch.randn(2, 2, requires_grad=True)
        loss, stats = module(
            logits,
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            torch.tensor([[0.9, 0.1], [0.1, 0.9]]),
            epoch=0,
        )
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(all(float(value) == 0.0 for value in stats.values()))
        self.assertIsNone(module._pending)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))
        for key, value in before.items():
            self.assertTrue(torch.equal(module.state_dict()[key], value))


class FreezeBatchNormTests(unittest.TestCase):
    def test_bn_stats_frozen_dropout_active_and_affine_gets_gradient(self) -> None:
        torch.manual_seed(7)
        model = nn.Sequential(
            nn.Linear(3, 8),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.Dropout(p=0.8),
            nn.Linear(8, 2),
        )
        model.train()
        batch_norm = model[1]
        before_mean = batch_norm.running_mean.clone()
        before_var = batch_norm.running_var.clone()
        before_batches = batch_norm.num_batches_tracked.clone()
        x = torch.randn(6, 3)

        with freeze_bn_running_stats(model):
            first = model(x)
            second = model(x)
            self.assertTrue(batch_norm.training)
            self.assertFalse(batch_norm.track_running_stats)
            self.assertTrue(model[3].training)
        self.assertTrue(batch_norm.training)
        self.assertTrue(batch_norm.track_running_stats)
        self.assertTrue(model[3].training)
        self.assertTrue(torch.equal(before_mean, batch_norm.running_mean))
        self.assertTrue(torch.equal(before_var, batch_norm.running_var))
        self.assertTrue(
            torch.equal(before_batches, batch_norm.num_batches_tracked)
        )
        self.assertFalse(torch.equal(first, second))

        (first.sum() + second.sum()).backward()
        self.assertIsNotNone(batch_norm.weight.grad)
        self.assertTrue(torch.isfinite(batch_norm.weight.grad).all())


class TriDistillTests(unittest.TestCase):
    def test_all_three_edges_are_active(self) -> None:
        module = TriDistill(temperature=1.0, warmup_epochs=0)
        labels = torch.tensor([0, 1])
        logits = {
            "fusion": torch.tensor([[3.0, 0.0], [0.0, 3.0]], requires_grad=True),
            "mel": torch.tensor([[2.0, 0.0], [0.0, 2.0]], requires_grad=True),
            "coch": torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True),
        }
        loss, stats = module(logits, labels, epoch=0)
        self.assertGreater(float(loss), 0.0)
        self.assertEqual(float(stats["td_active_edges"]), 6.0)
        self.assertEqual(float(stats["td_active_edge_fusion_mel"]), 2.0)
        self.assertEqual(float(stats["td_active_edge_fusion_coch"]), 2.0)
        self.assertEqual(float(stats["td_active_edge_mel_coch"]), 2.0)
        self.assertEqual(float(stats["td_teacher_fusion"]), 4.0)
        self.assertEqual(float(stats["td_teacher_mel"]), 2.0)
        self.assertEqual(float(stats["td_teacher_coch"]), 0.0)
        loss.backward()
        # Fusion is the teacher on both incident edges and therefore receives
        # no gradient; mel/coch are students on at least one edge.
        self.assertTrue(
            logits["fusion"].grad is None
            or torch.equal(
                logits["fusion"].grad, torch.zeros_like(logits["fusion"])
            )
        )
        self.assertGreater(float(logits["mel"].grad.abs().sum()), 0.0)

    def test_disabled_is_exact_zero(self) -> None:
        module = TriDistill(
            temperature=1.0, warmup_epochs=0, enabled=False
        )
        logits = {
            name: torch.randn(2, 2, requires_grad=True)
            for name in ("fusion", "mel", "coch")
        }
        loss, stats = module(logits, torch.tensor([0, 1]), epoch=0)
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(all(float(value) == 0.0 for value in stats.values()))
        loss.backward()
        for tensor in logits.values():
            self.assertTrue(torch.equal(tensor.grad, torch.zeros_like(tensor)))

    def test_zero_positive_margin_yields_zero_without_nan(self) -> None:
        module = TriDistill(temperature=1.0, warmup_epochs=0)
        labels = torch.tensor([0, 0])
        logits = {
            name: torch.tensor(
                [[0.0, 2.0], [0.0, 3.0]], requires_grad=True
            )
            for name in ("fusion", "mel", "coch")
        }
        loss, stats = module(logits, labels, epoch=0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(float(stats["td_active_edges"]), 0.0)
        loss.backward()
        for tensor in logits.values():
            self.assertTrue(
                tensor.grad is None
                or torch.equal(tensor.grad, torch.zeros_like(tensor))
            )

    def test_exact_tie_uses_fixed_fusion_then_mel_priority(self) -> None:
        module = TriDistill(temperature=1.0, warmup_epochs=0)
        labels = torch.tensor([0])
        # Fusion and mel have the same positive margin but different
        # distributions. Coch is GT-inconsistent (zero margin).
        logits = {
            "fusion": torch.log(
                torch.tensor([[0.6, 0.3, 0.1]], requires_grad=False)
            ).requires_grad_(),
            "mel": torch.log(
                torch.tensor([[0.6, 0.1, 0.3]], requires_grad=False)
            ).requires_grad_(),
            "coch": torch.log(
                torch.tensor([[0.2, 0.4, 0.4]], requires_grad=False)
            ).requires_grad_(),
        }
        routes = module.route_teachers(logits, labels)
        self.assertEqual(int(routes["fusion-mel"][0]), 1)
        self.assertEqual(int(routes["fusion-coch"][0]), 1)
        self.assertEqual(int(routes["mel-coch"][0]), 1)

        loss, _ = module(logits, labels, epoch=0)
        loss.backward()
        self.assertTrue(
            logits["fusion"].grad is None
            or torch.equal(
                logits["fusion"].grad, torch.zeros_like(logits["fusion"])
            )
        )
        self.assertGreater(float(logits["mel"].grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
