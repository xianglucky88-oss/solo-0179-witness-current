import random
import unittest

from witnesscurrent import (
    RBF,
    Sample,
    SupplyStation,
    AuthorizationService,
    PrefixEvidenceRegistry,
    approximate_mmd,
    random_features,
    random_feature_similarity,
    run_authorization,
    stable_random_features,
)
from witnesscurrent.authorization import (
    DEFAULT_TARGET_WIDTH,
    authorization_seed,
    prefix_radius,
)
from witnesscurrent.gram import gram
from witnesscurrent.mmd import mmd
from examples.workflows import fixture


def translated(rows, shift):
    return [
        Sample(row.key, tuple(value + delta for value, delta in zip(row.vector, shift)), row.block)
        for row in rows
    ]


class StableFeatureTests(unittest.TestCase):
    def test_self_similarity_is_one_and_translation_invariant(self):
        rows = fixture().rows
        features = stable_random_features(2, 32, 1.0, 20261211)
        legacy = random_features(2, 32, 1.0, 20261211)
        for row in rows:
            self.assertLess(abs(features.similarity(row.vector, row.vector) - 1.0), 1e-9)
            self.assertLess(
                abs(random_feature_similarity(legacy, row.vector, row.vector) - 1.0),
                1e-9,
            )
            self.assertEqual(
                legacy.difference_similarity(row.vector, row.vector),
                legacy.stable_view().similarity(row.vector, row.vector),
            )

        shift = (1000, -500)
        moved = translated(rows, shift)
        moved_features = stable_random_features(2, 32, 1.0, 20261211)
        for original, changed in zip(rows, moved):
            self.assertLess(
                abs(features.similarity(original.vector, original.vector)
                    - moved_features.similarity(changed.vector, changed.vector)),
                1e-9,
            )

        pairs = [(rows[i], rows[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))]
        moved_pairs = [(moved[i], moved[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))]
        for (a, b), (c, d) in zip(pairs, moved_pairs):
            self.assertLess(
                abs(features.similarity(a.vector, b.vector)
                    - moved_features.similarity(c.vector, d.vector)),
                1e-9,
            )

    def test_direction_distribution_matches_gaussian_bandwidth(self):
        features = stable_random_features(1, 2048, 2.0, 7)
        # The generated directions have variance 1/bandwidth**2.
        variance = sum(w[0] * w[0] for w in features.directions) / features.count
        self.assertAlmostEqual(variance, 0.25, delta=0.03)
        self.assertIsNotNone(RBF(2.0))


class AuthorizationEstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = fixture()
        cls.exact = mmd(gram(cls.bundle, RBF(1.0)), cls.bundle.original, biased=True)
        cls.station_a = SupplyStation("east-station", list(cls.bundle.rows[:4]))
        cls.station_b = SupplyStation("west-station", list(cls.bundle.rows[4:]))

    def test_each_authorization_is_bounded_and_centered_on_target(self):
        service = AuthorizationService(
            self.station_a, self.station_b, master_seed=19, bandwidth=1.0, feature_count=4
        )
        estimates = [service.sample(authorization_id).estimate for authorization_id in range(1, 501)]
        self.assertTrue(all(0.0 <= value <= 4.0 for value in estimates))
        self.assertLess(abs(sum(estimates) / len(estimates) - self.exact), 0.12)

    def test_stable_map_uses_existing_biased_approximate_formula(self):
        seed = authorization_seed(19, 1)
        features = stable_random_features(self.bundle.dimension, 2, 1.0, seed)
        via_existing_query = approximate_mmd(self.bundle, features)
        via_stations = run_authorization(
            self.station_a, self.station_b, 1, master_seed=19, feature_count=2
        ).estimate
        self.assertEqual(via_existing_query, via_stations)

    def test_order_and_coordinate_translation_do_not_change_outputs(self):
        original = AuthorizationService(
            self.station_a, self.station_b, master_seed=77, bandwidth=1.0, feature_count=2
        )
        rows_a = list(self.bundle.rows[:4])
        rows_b = list(self.bundle.rows[4:])
        random.Random(9).shuffle(rows_a)
        random.Random(10).shuffle(rows_b)
        reordered = AuthorizationService(
            SupplyStation("reordered-a", rows_a),
            SupplyStation("reordered-b", rows_b),
            master_seed=77,
            bandwidth=1.0,
            feature_count=2,
        )
        shifted_a = translated(self.bundle.rows[:4], (12345.0, -6789.0))
        shifted_b = translated(self.bundle.rows[4:], (12345.0, -6789.0))
        shifted = AuthorizationService(
            SupplyStation("shifted-a", shifted_a),
            SupplyStation("shifted-b", shifted_b),
            master_seed=77,
            bandwidth=1.0,
            feature_count=2,
        )
        for authorization_id in range(1, 49):
            y0 = original.sample(authorization_id).estimate
            y_order = reordered.sample(authorization_id).estimate
            y_shift = shifted.sample(authorization_id).estimate
            self.assertLess(abs(y0 - y_order), 1e-9)
            self.assertLess(abs(y0 - y_shift), 1e-9)

    def test_registry_prefix_endpoints_are_invariant(self):
        shift = (1000.0, -500.0)
        shifted_a = translated(self.bundle.rows[:4], shift)
        shifted_b = translated(self.bundle.rows[4:], shift)
        rows_a = list(self.bundle.rows[:4])
        rows_b = list(self.bundle.rows[4:])
        random.Random(21).shuffle(rows_a)
        random.Random(22).shuffle(rows_b)

        original = AuthorizationService(self.station_a, self.station_b, master_seed=77, feature_count=2)
        reordered = AuthorizationService(
            SupplyStation("shuffled-a", rows_a),
            SupplyStation("shuffled-b", rows_b),
            master_seed=77,
            feature_count=2,
        )
        moved = AuthorizationService(
            SupplyStation("shifted-a", shifted_a),
            SupplyStation("shifted-b", shifted_b),
            master_seed=77,
            feature_count=2,
        )
        registries = [PrefixEvidenceRegistry(0.95, 0.125) for _ in range(3)]
        services = [original, reordered, moved]
        for authorization_id in range(1, 65):
            for registry, service in zip(registries, services):
                registry.receive(authorization_id, service.sample(authorization_id).estimate)

        base = registries[0]
        for other in registries[1:]:
            self.assertEqual(base.confirmed_prefix, other.confirmed_prefix)
            self.assertEqual(base.conflict_id, other.conflict_id)
            for prefix in range(1, 65):
                left, right = base.report(prefix), other.report(prefix)
                self.assertEqual(left.status, right.status)
                self.assertLess(abs(left.average_estimate - right.average_estimate), 1e-9)
                self.assertLess(abs(left.interval.lower - right.interval.lower), 1e-9)
                self.assertLess(abs(left.interval.upper - right.interval.upper), 1e-9)
                if left.common_range is not None and right.common_range is not None:
                    self.assertLess(
                        abs(left.common_range.lower - right.common_range.lower), 1e-9
                    )
                    self.assertLess(
                        abs(left.common_range.upper - right.common_range.upper), 1e-9
                    )


class PrefixRegistryTests(unittest.TestCase):
    def test_gaps_future_packets_and_retransmissions(self):
        registry = PrefixEvidenceRegistry(0.95, 0.125)
        self.assertIsNone(registry.receive(2, 0.2))
        self.assertEqual(registry.confirmed_prefix, 0)
        self.assertIsNone(registry.receive(3, 0.4))
        self.assertEqual(registry.confirmed_prefix, 0)

        first = registry.receive(1, 0.1)
        self.assertEqual(registry.confirmed_prefix, 3)
        self.assertEqual(first.prefix, 3)
        self.assertEqual(len(registry.reports()), 3)
        self.assertAlmostEqual(registry.report(2).average_estimate, 0.15)

        registry.receive(2, 999.0)  # retransmission is ignored
        self.assertEqual(registry.confirmed_prefix, 3)
        self.assertAlmostEqual(registry.report(2).average_estimate, 0.15)

    def test_out_of_order_delivery_has_same_prefix_state(self):
        bundle = fixture()
        service = AuthorizationService(
            SupplyStation("a", list(bundle.rows[:4])),
            SupplyStation("b", list(bundle.rows[4:])),
            master_seed=31,
            feature_count=1,
        )
        estimates = {i: service.sample(i).estimate for i in range(1, 81)}

        sequential = PrefixEvidenceRegistry(0.95, 0.125)
        for i in range(1, 81):
            sequential.receive(i, estimates[i])

        order = list(range(1, 81))
        random.Random(123).shuffle(order)
        reordered = PrefixEvidenceRegistry(0.95, 0.125)
        for i in order:
            reordered.receive(i, estimates[i])
        reordered.receive(1, estimates[1])

        self.assertEqual(sequential.confirmed_prefix, reordered.confirmed_prefix, 80)
        self.assertEqual(sequential.conflict_id, reordered.conflict_id)
        for k in range(1, 81):
            left, right = sequential.report(k), reordered.report(k)
            self.assertEqual(left.status, right.status)
            self.assertEqual(left.average_estimate, right.average_estimate)
            self.assertEqual(left.interval.lower, right.interval.lower)
            self.assertEqual(left.interval.upper, right.interval.upper)
            self.assertEqual(left.common_range, right.common_range)

    def test_65536_width_bound_and_qualified_status(self):
        self.assertLessEqual(2 * prefix_radius(65_536, 0.95), DEFAULT_TARGET_WIDTH)
        registry = PrefixEvidenceRegistry(0.95, DEFAULT_TARGET_WIDTH)
        for authorization_id in range(1, 65_537):
            registry.receive(authorization_id, 2.0)
        report = registry.report(65_536)
        self.assertIsNone(report.conflict_id)
        self.assertTrue(report.is_qualified)
        self.assertIsNotNone(report.common_range)
        self.assertLessEqual(report.common_width, 1.0 / 8.0)
        self.assertGreater(report.interval.width, 0.0)
        self.assertLessEqual(report.interval.width, 1.0 / 8.0)

    def test_first_conflict_evidence_is_retained(self):
        sequence = [0.0] * 4 + [4.0] * 1311
        registry = PrefixEvidenceRegistry(0.95, 1.0 / 8.0)
        for authorization_id, estimate in enumerate(sequence, start=1):
            registry.receive(authorization_id, estimate)
        conflict = registry.report(1315)
        self.assertEqual(registry.conflict_id, 1315)
        self.assertTrue(conflict.is_conflicted)
        self.assertIsNone(conflict.common_range)
        self.assertIsNotNone(conflict.conflict_interval)
        self.assertIsNotNone(conflict.previous_common_range)
        self.assertIsNone(
            conflict.conflict_interval.intersection(conflict.previous_common_range)
        )
        self.assertEqual(conflict.previous_common_range, registry.report(1314).common_range)

        registry.receive(1316, 4.0)
        registry.receive(1315, 0.0)
        later = registry.report(1316)
        self.assertEqual(registry.conflict_id, 1315)
        self.assertTrue(later.is_conflicted)
        self.assertFalse(later.is_qualified)


if __name__ == "__main__":
    unittest.main()
