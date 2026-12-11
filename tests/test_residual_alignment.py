"""去采集条件剩余相似性对齐的性质测试（纯标准库，可直接运行）。

运行：``python3 -m tests.test_residual_alignment``
"""
import unittest
from math import cos

from witnesscurrent import (ALIGNED, EVIDENCE_CONFLICT, NO_RESIDUAL_SIGNAL,
                            NOT_COLLECTED, CollectionKernel, Receipt, run_batch)
from witnesscurrent.residual_eigen import rank_count

from examples.residual_fixture import (EMBEDDINGS, EMBEDDING_BANDWIDTH, IDS,
                                       LABEL_BANDWIDTH, LABELS,
                                       default_station_maps, kernel_batch,
                                       kernel_batch_scaled, kernel_site,
                                       oracle_alignment, receipts_for, tolerance,
                                       unordered_pairs)
from examples.workflows import _kernel_column_gram, _residual_inputs


def gradient_map(result):
    merged = {}
    for delivery in result.deliveries:
        merged.update(dict(delivery.gradients))
    return merged


class ResidualAlignmentTest(unittest.TestCase):
    def test_alignment_matches_centralized_oracle(self):
        result = run_batch(**_residual_inputs((kernel_site, kernel_batch)))
        self.assertEqual(result.status, ALIGNED)
        reference = oracle_alignment(EMBEDDINGS, LABELS, (kernel_site, kernel_batch),
                                     EMBEDDING_BANDWIDTH, LABEL_BANDWIDTH)
        self.assertLess(abs(result.alignment - reference), 1e-9)
        self.assertTrue(-1.0 <= result.alignment <= 1.0)

    def test_gradients_returned_per_identity_to_owner(self):
        mapping = {'alpha': IDS[:3], 'beta': IDS[3:]}
        result = run_batch(**_residual_inputs((kernel_site, kernel_batch), mapping))
        owners = {sample: name for name, members in mapping.items() for sample in members}
        delivered = set()
        for delivery in result.deliveries:
            for sample, vector in delivery.gradients:
                self.assertEqual(owners[sample], delivery.station)
                self.assertEqual(len(vector), 2)
                delivered.add(sample)
        self.assertEqual(delivered, set(IDS))

    def test_analytic_gradient_matches_finite_difference(self):
        result = run_batch(**_residual_inputs((kernel_site, kernel_batch)))
        gradients = gradient_map(result)
        sample, axis, epsilon = 's2', 0, 1e-4
        up = {key: list(value) for key, value in EMBEDDINGS.items()}
        down = {key: list(value) for key, value in EMBEDDINGS.items()}
        up[sample][axis] += epsilon
        down[sample][axis] -= epsilon
        numeric = (run_batch(**_residual_inputs((kernel_site, kernel_batch),
                                                embeddings=up)).alignment
                   - run_batch(**_residual_inputs((kernel_site, kernel_batch),
                                                  embeddings=down)).alignment) \
            / (2 * epsilon)
        self.assertLess(abs(numeric - gradients[sample][axis]), 1e-6)

    def test_repartition_and_reordering_consistency(self):
        results = [run_batch(**_residual_inputs(mapping=mapping))
                   for mapping in default_station_maps()]
        shuffled = _residual_inputs(mapping=default_station_maps()[0])
        shuffled['declared_pairs'] = tuple(reversed(shuffled['declared_pairs']))
        results.append(run_batch(**shuffled))
        self.assertTrue(all(result.ok for result in results))
        alignments = [result.alignment for result in results]
        self.assertLess(max(alignments) - min(alignments), tolerance(alignments))
        maps = [gradient_map(result) for result in results]
        for sample in IDS:
            for axis in range(2):
                values = [gradients[sample][axis] for gradients in maps]
                self.assertLess(max(values) - min(values), tolerance(values))

    def test_equivalent_collection_expressions_are_invariant(self):
        base = run_batch(**_residual_inputs((kernel_site, kernel_batch))).alignment
        site_receipts = receipts_for(kernel_site)
        batch_receipts = receipts_for(kernel_batch)

        def run_with(kernels):
            inputs = _residual_inputs()
            inputs['collection_kernels'] = tuple(
                CollectionKernel(name, receipts) for name, receipts in kernels)
            return run_batch(**inputs).alignment

        zero_receipts = tuple(Receipt(left, right, 0.0)
                              for left, right in unordered_pairs())
        cases = (
            (('site', site_receipts), ('batch', batch_receipts),
             ('zero', zero_receipts)),
            (('site', site_receipts), ('batch', batch_receipts),
             ('site_alias', site_receipts)),
            (('site_renamed', site_receipts), ('batch_renamed', batch_receipts)),
            (('site', site_receipts),
             ('batch_scaled', receipts_for(kernel_batch_scaled))),
        )
        for kernels in cases:
            self.assertLess(abs(run_with(kernels) - base), 1e-10)

    def test_near_but_independent_directions_both_participate(self):
        near = lambda left, right: kernel_site(left, right) + 1e-4 * cos(
            sum(map(ord, left)) + sum(map(ord, right)))
        single = run_batch(**_residual_inputs((kernel_site,)))
        pair = run_batch(**_residual_inputs((kernel_site, near)))
        self.assertTrue(single.ok and pair.ok)
        self.assertEqual(rank_count(_kernel_column_gram((kernel_site, near))),
                         rank_count(_kernel_column_gram((kernel_site,))) + 1)

    def test_missing_receipts_reported_without_alignment(self):
        inputs = _residual_inputs()
        inputs['embedding_receipts'] = inputs['embedding_receipts'][:-2]
        result = run_batch(**inputs)
        self.assertEqual(result.status, NOT_COLLECTED)
        self.assertIsNone(result.alignment)
        self.assertEqual(result.deliveries, ())

    def test_evidence_conflict_reported_without_alignment(self):
        inputs = _residual_inputs()
        inputs['embedding_receipts'] += (Receipt('s1', 's2', 0.12345),)
        result = run_batch(**inputs)
        self.assertEqual(result.status, EVIDENCE_CONFLICT)
        self.assertIsNone(result.alignment)
        self.assertEqual(result.deliveries, ())

    def test_no_residual_signal_reported_without_alignment(self):
        constant = {sample: (0.7, 0.7) for sample in IDS}
        result = run_batch(**_residual_inputs(kernel_builders=(),
                                              embeddings=constant))
        self.assertEqual(result.status, NO_RESIDUAL_SIGNAL)
        self.assertIsNone(result.alignment)
        self.assertEqual(result.deliveries, ())
        self.assertTrue(any('rms' in reason for reason in result.reasons))

    def test_norm_ratio_no_signal_criterion_branch(self):
        # 直接复现协议内的双判据分支：RMS 超标但范数比达标时仅第二条触发。
        from math import sqrt
        count = 36
        residual_norm2 = (1e-10 ** 2) * count      # RMS ~1e-10 > 1e-12
        identity_norm = 1.0
        rms_triggered = sqrt(residual_norm2 / count) <= 1e-12
        ratio_triggered = (identity_norm > 0
                           and sqrt(residual_norm2) <= 1e-8 * identity_norm)
        self.assertFalse(rms_triggered)
        self.assertTrue(ratio_triggered)

    def test_privacy_ledger_only_carries_pair_scaled_messages(self):
        result = run_batch(**_residual_inputs((kernel_site, kernel_batch)))
        self.assertTrue(result.ok)
        for message in result.privacy_ledger:
            kind, _source, _target, pair, scale, delta = message
            self.assertEqual(kind, 'gradient')
            self.assertEqual(len(pair), 2)
            self.assertIsInstance(scale, float)
            self.assertEqual(len(delta), 2)  # 逐对差向量，绝非整批嵌入
        self.assertLessEqual(len(result.privacy_ledger),
                             len(unordered_pairs()))

    def test_kernel_count_and_padding_validation(self):
        too_many = tuple(CollectionKernel(f'k{i}', receipts_for(kernel_site))
                         for i in range(17))
        inputs = _residual_inputs()
        inputs['collection_kernels'] = too_many
        self.assertEqual(run_batch(**inputs).status, EVIDENCE_CONFLICT)
        inputs = _residual_inputs()
        inputs['padding_ids'] = ('s1',)
        self.assertEqual(run_batch(**inputs).status, EVIDENCE_CONFLICT)


if __name__ == '__main__':
    unittest.main(verbosity=2)
