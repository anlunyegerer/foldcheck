"""置信度校准指标的单元测试。

这些测试大量使用**手工构造的理想数据** (完美校准、完全错位、完美排序等),
它们的期望值可以用纸笔算出来, 因此测试本身不依赖任何真实模型输出或实验
数据。所有随机用法都固定了 seed。
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from foldcheck.calibration import (  # noqa: E402
    IsotonicCalibrator,
    TemperatureScaler,
    auroc,
    aurc,
    average_precision,
    binarize_by_error,
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
    negative_log_likelihood,
    prob_to_logit,
    reliability_curve,
    risk_coverage_curve,
    sigmoid,
)


def _perfectly_calibrated_bins(targets, counts):
    """构造分箱内 accuracy 恰好等于 mean_conf 的理想校准数据。

    Parameters
    ----------
    targets:
        每个箱子的目标准确率/平均置信度。
    counts:
        每个箱子的样本数。

    Returns
    -------
    (conf, correct)
        逐样本的置信度与 0/1 标签。

    Notes
    -----
    实现方式是让同一个箱子里所有样本的 ``conf`` 都**严格相等**, 而且
    ``correct == 1`` 的样本数恰为 ``round(target * count)`` 个。于是该箱的
    ``mean_conf == target``, ``accuracy == round(target * count) / count``。
    只要 ``target * count`` 是整数, 两者就精确相等, ECE 的每一项都恰好为 0。
    """
    conf_list = []
    correct_list = []
    for target, count in zip(targets, counts):
        positive = int(round(float(target) * int(count)))
        conf_list.extend([float(target)] * int(count))
        correct_list.extend([1.0] * positive + [0.0] * (int(count) - positive))
    return np.asarray(conf_list, dtype=np.float64), np.asarray(correct_list, dtype=np.float64)


class TestBinarize(unittest.TestCase):
    """``binarize_by_error`` 的边界行为。"""

    def test_threshold_is_strict(self) -> None:
        errors = np.asarray([0.0, 1.999, 2.0, 2.001, 10.0], dtype=np.float64)
        labels = binarize_by_error(errors, threshold=2.0)
        np.testing.assert_array_equal(labels, [1, 1, 0, 0, 0])

    def test_empty_and_dtype(self) -> None:
        labels = binarize_by_error(np.zeros((0,), dtype=np.float64))
        self.assertEqual(labels.shape, (0,))
        self.assertEqual(labels.dtype, np.int64)

    def test_custom_threshold(self) -> None:
        errors = np.asarray([0.4, 0.6], dtype=np.float64)
        np.testing.assert_array_equal(binarize_by_error(errors, threshold=0.5), [1, 0])


class TestReliabilityCurve(unittest.TestCase):
    """可靠性图的分箱行为。"""

    def test_perfectly_calibrated_curve(self) -> None:
        conf, correct = _perfectly_calibrated_bins([0.15, 0.55, 0.95], [20, 20, 20])
        curve = reliability_curve(conf, correct, n_bins=10)
        self.assertEqual(len(curve), 3)
        for entry in curve:
            self.assertAlmostEqual(entry["mean_conf"], entry["accuracy"], places=12)
            self.assertAlmostEqual(entry["count"], 20.0)
        # 第一个箱子覆盖 [0.1, 0.2), 最后一个覆盖 [0.9, 1.0]。
        self.assertAlmostEqual(curve[0]["bin_lo"], 0.1)
        self.assertAlmostEqual(curve[0]["bin_hi"], 0.2)
        self.assertAlmostEqual(curve[-1]["bin_lo"], 0.9)
        self.assertAlmostEqual(curve[-1]["bin_hi"], 1.0)

    def test_empty_bins_are_skipped(self) -> None:
        # 所有样本都落在 [0.9, 1.0] 这一个箱子里, 其余 9 个箱子必须被跳过。
        conf = np.full(10, 0.95, dtype=np.float64)
        correct = np.ones(10, dtype=np.float64)
        curve = reliability_curve(conf, correct, n_bins=10)
        self.assertEqual(len(curve), 1)
        self.assertAlmostEqual(curve[0]["bin_lo"], 0.9)
        self.assertAlmostEqual(curve[0]["bin_hi"], 1.0)

    def test_conf_equal_to_one_is_kept(self) -> None:
        conf = np.asarray([1.0, 1.0], dtype=np.float64)
        correct = np.asarray([1.0, 1.0], dtype=np.float64)
        curve = reliability_curve(conf, correct, n_bins=10)
        self.assertEqual(len(curve), 1)
        self.assertAlmostEqual(curve[0]["bin_hi"], 1.0)
        self.assertAlmostEqual(curve[0]["mean_conf"], 1.0)

    def test_empty_input(self) -> None:
        curve = reliability_curve(np.zeros((0,)), np.zeros((0,)), n_bins=10)
        self.assertEqual(curve, [])

    def test_invalid_bins(self) -> None:
        with self.assertRaises(ValueError):
            reliability_curve(np.asarray([0.5]), np.asarray([1.0]), n_bins=0)


class TestCalibrationErrors(unittest.TestCase):
    """ECE / MCE / Brier / NLL 的数值正确性。"""

    def test_ece_of_perfectly_calibrated_data_is_zero(self) -> None:
        conf, correct = _perfectly_calibrated_bins([0.1, 0.3, 0.7, 0.9], [10, 10, 10, 10])
        self.assertLess(expected_calibration_error(conf, correct, n_bins=10), 1e-9)
        self.assertLess(maximum_calibration_error(conf, correct, n_bins=10), 1e-9)

    def test_ece_of_constant_overconfident_confidence(self) -> None:
        # conf 恒为 0.9, 实际正确率 0.1 -> ECE = |0.1 - 0.9| = 0.8
        conf = np.full(20, 0.9, dtype=np.float64)
        correct = np.asarray([1.0] * 2 + [0.0] * 18, dtype=np.float64)
        self.assertAlmostEqual(expected_calibration_error(conf, correct, n_bins=10), 0.8, places=12)
        self.assertAlmostEqual(maximum_calibration_error(conf, correct, n_bins=10), 0.8, places=12)
        # Brier = mean((0.9 - y)^2) = (2 * 0.01 + 18 * 0.81) / 20 = 0.73
        self.assertAlmostEqual(brier_score(conf, correct), 0.73, places=12)

    def test_ece_hand_computable_two_bins(self) -> None:
        # 箱 1: conf=0.2, 20 个样本, 10 个正确 -> |0.5 - 0.2| = 0.3, 权重 20/40
        # 箱 2: conf=0.8, 20 个样本, 10 个正确 -> |0.5 - 0.8| = 0.3, 权重 20/40
        # ECE = 0.5 * 0.3 + 0.5 * 0.3 = 0.3
        conf = np.asarray([0.2] * 20 + [0.8] * 20, dtype=np.float64)
        correct = np.asarray([1.0] * 10 + [0.0] * 10 + [1.0] * 10 + [0.0] * 10, dtype=np.float64)
        self.assertAlmostEqual(
            expected_calibration_error(conf, correct, n_bins=10), 0.3, places=12
        )
        self.assertAlmostEqual(
            maximum_calibration_error(conf, correct, n_bins=10), 0.3, places=12
        )

    def test_brier_zero_when_conf_equals_labels(self) -> None:
        conf = np.asarray([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
        correct = np.asarray([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
        self.assertEqual(brier_score(conf, correct), 0.0)

    def test_nll_hand_computable(self) -> None:
        # 四个样本: 两个 conf=1.0 且正确, 两个 conf=0.0 且错误。
        # conf 会被夹到 [1e-12, 1-1e-12], 因此 NLL 应该非常接近 0。
        conf = np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
        correct = np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
        self.assertLess(negative_log_likelihood(conf, correct), 1e-9)
        # 完全反了: 每一项都是 -log(1e-12) ~ 27.6
        self.assertGreater(negative_log_likelihood(1.0 - conf, correct), 20.0)

    def test_empty_inputs_return_nan(self) -> None:
        empty = np.zeros((0,), dtype=np.float64)
        self.assertTrue(math.isnan(expected_calibration_error(empty, empty)))
        self.assertTrue(math.isnan(maximum_calibration_error(empty, empty)))
        self.assertTrue(math.isnan(brier_score(empty, empty)))
        self.assertTrue(math.isnan(negative_log_likelihood(empty, empty)))
        self.assertTrue(math.isnan(auroc(empty, empty)))
        self.assertTrue(math.isnan(average_precision(empty, empty)))
        self.assertTrue(math.isnan(aurc(empty, empty)))

    def test_single_element(self) -> None:
        conf = np.asarray([0.7], dtype=np.float64)
        correct = np.asarray([1.0], dtype=np.float64)
        self.assertAlmostEqual(brier_score(conf, correct), 0.09, places=12)
        self.assertAlmostEqual(expected_calibration_error(conf, correct, n_bins=10), 0.3, places=12)
        # 只有一类的标签, AUROC 约定为 0.5。
        self.assertEqual(auroc(conf, correct), 0.5)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            brier_score(np.zeros(3), np.zeros(4))
        with self.assertRaises(ValueError):
            auroc(np.zeros(3), np.zeros(4))


class TestAuroc(unittest.TestCase):
    """AUROC 的秩和实现。"""

    def test_perfect_ranking(self) -> None:
        scores = np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        labels = np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        self.assertAlmostEqual(auroc(scores, labels), 1.0, places=12)

    def test_reversed_ranking(self) -> None:
        scores = np.asarray([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
        labels = np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        self.assertAlmostEqual(auroc(scores, labels), 0.0, places=12)

    def test_constant_scores(self) -> None:
        scores = np.full(6, 0.5, dtype=np.float64)
        labels = np.asarray([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
        self.assertAlmostEqual(auroc(scores, labels), 0.5, places=12)

    def test_ties_use_average_ranks(self) -> None:
        # 正样本分数 [0.5, 1.0], 负样本 [0.5, 1.0] -> 完全对称, AUROC 应为 0.5。
        scores = np.asarray([0.5, 1.0, 1.0, 0.5], dtype=np.float64)
        labels = np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
        self.assertAlmostEqual(auroc(scores, labels), 0.5, places=12)

    def test_single_class_returns_half(self) -> None:
        scores = np.asarray([0.1, 0.2, 0.3], dtype=np.float64)
        self.assertEqual(auroc(scores, np.ones(3)), 0.5)
        self.assertEqual(auroc(scores, np.zeros(3)), 0.5)


class TestAveragePrecision(unittest.TestCase):
    """AP 的阶梯积分实现。"""

    def test_hand_computable(self) -> None:
        # scores 降序: 0.8(正), 0.4(正), 0.35(负), 0.1(负), n_pos = 2
        #   rank 1: precision = 1/1 -> 正 -> 累计 1.0
        #   rank 2: precision = 2/2 -> 正 -> 累计 1.0
        # AP = (1.0 + 1.0) / 2 = 1.0
        scores = np.asarray([0.1, 0.4, 0.35, 0.8], dtype=np.float64)
        labels = np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        self.assertAlmostEqual(average_precision(scores, labels), 1.0, places=12)

    def test_worst_case(self) -> None:
        # 正样本分数最低: 降序后最后才出现 -> 累计精度 = 1/3, AP = (1/3)/2
        scores = np.asarray([0.9, 0.8, 0.1], dtype=np.float64)
        labels = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        self.assertAlmostEqual(average_precision(scores, labels), (1.0 / 3.0) / 1.0, places=12)

    def test_no_positives_returns_zero(self) -> None:
        scores = np.asarray([0.1, 0.2], dtype=np.float64)
        self.assertEqual(average_precision(scores, np.zeros(2)), 0.0)


class TestRiskCoverage(unittest.TestCase):
    """risk-coverage 曲线与 AURC。"""

    def test_hand_computable_curve(self) -> None:
        # conf  [0.9, 0.8, 0.2, 0.1], correct [1, 0, 1, 0]
        # 按 conf 降序后 correct = [1, 0, 1, 0]
        # k=1: coverage 0.25, risk 1 - 1/1 = 0
        # k=2: coverage 0.50, risk 1 - 1/2 = 0.5
        # k=3: coverage 0.75, risk 1 - 2/3 = 1/3
        # k=4: coverage 1.00, risk 1 - 2/4 = 0.5
        conf = np.asarray([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
        correct = np.asarray([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
        coverages, risks = risk_coverage_curve(conf, correct)
        np.testing.assert_allclose(coverages, [0.25, 0.5, 0.75, 1.0], atol=1e-12)
        np.testing.assert_allclose(risks, [0.0, 0.5, 1.0 / 3.0, 0.5], atol=1e-12)
        # 梯形积分: 0.25 * (0 + 0.5)/2 + 0.25 * (0.5 + 1/3)/2 + 0.25 * (1/3 + 0.5)/2
        expected = 0.25 * (0.5 / 2.0) + 0.25 * ((0.5 + 1.0 / 3.0) / 2.0) + 0.25 * ((1.0 / 3.0 + 0.5) / 2.0)
        self.assertAlmostEqual(aurc(conf, correct), expected, places=12)

    def test_perfect_confidence_gives_lower_aurc(self) -> None:
        # 完全正确的排序 (正确残基置信度最高) 的 AURC 必须严格小于完全错误的排序。
        correct = np.asarray([1.0] * 10 + [0.0] * 10, dtype=np.float64)
        good_conf = np.asarray([0.9] * 10 + [0.1] * 10, dtype=np.float64)
        bad_conf = np.asarray([0.1] * 10 + [0.9] * 10, dtype=np.float64)
        self.assertLess(aurc(good_conf, correct), aurc(bad_conf, correct))

    def test_single_element(self) -> None:
        conf = np.asarray([0.5], dtype=np.float64)
        correct = np.asarray([1.0], dtype=np.float64)
        coverages, risks = risk_coverage_curve(conf, correct)
        np.testing.assert_allclose(coverages, [1.0])
        np.testing.assert_allclose(risks, [0.0])
        self.assertEqual(aurc(conf, correct), 0.0)


class TestTemperatureScaler(unittest.TestCase):
    """温度标定。"""

    def test_fit_recovers_true_temperature(self) -> None:
        # 标签由 sigmoid(logit / T_true) 采样得到, 因此最优温度就是 T_true。
        # 从 logit 到标签的噪声等价于标准 logistic 噪声乘以 T_true。
        true_temperature = 1.5
        rng = np.random.default_rng(20260720)
        logits = rng.normal(0.0, 2.0, size=40000)
        probabilities = sigmoid(logits / true_temperature)
        labels = (rng.random(probabilities.shape[0]) < probabilities).astype(np.float64)

        scaler = TemperatureScaler().fit(logits, labels)
        # 容差取 0.5-2 倍, 避免统计涨落导致测试脆弱。
        self.assertGreater(scaler.temperature_, 0.5 * true_temperature)
        self.assertLess(scaler.temperature_, 2.0 * true_temperature)
        self.assertAlmostEqual(scaler.temperature_, math.exp(scaler.log_temperature_), places=12)

    def test_transform_is_probability(self) -> None:
        logits = np.asarray([-50.0, -1.0, 0.0, 1.0, 50.0], dtype=np.float64)
        scaler = TemperatureScaler()
        self.assertEqual(scaler.temperature_, 1.0)
        probabilities = scaler.transform(logits)
        self.assertTrue(bool(np.all(probabilities >= 0.0)))
        self.assertTrue(bool(np.all(probabilities <= 1.0)))
        self.assertAlmostEqual(probabilities[2], 0.5, places=12)
        # T = 1 时 transform 就是 sigmoid。
        np.testing.assert_allclose(probabilities, sigmoid(logits), atol=1e-12)

    def test_constant_logits_gives_temperature_away_from_overconfidence(self) -> None:
        # 打分恒定 (无法区分) 且正例占一半: 最优做法是把概率拉到 0.5 附近,
        # 也就是需要 T > 1。
        logits = np.zeros(200, dtype=np.float64)
        labels = np.asarray([1.0, 0.0] * 100, dtype=np.float64)
        scaler = TemperatureScaler().fit(logits, labels)
        self.assertGreaterEqual(scaler.temperature_, 1.0)
        self.assertAlmostEqual(scaler.transform(logits)[0], 0.5, places=6)

    def test_degenerate_inputs_keep_temperature_one(self) -> None:
        empty = np.zeros((0,), dtype=np.float64)
        self.assertEqual(TemperatureScaler().fit(empty, empty).temperature_, 1.0)
        logits = np.asarray([0.1, 0.2, 0.3], dtype=np.float64)
        self.assertEqual(TemperatureScaler().fit(logits, np.ones(3)).temperature_, 1.0)
        self.assertEqual(TemperatureScaler().fit(logits, np.zeros(3)).temperature_, 1.0)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            TemperatureScaler().fit(np.zeros(3), np.zeros(4))

    def test_prob_to_logit_round_trip(self) -> None:
        probabilities = np.asarray([0.05, 0.5, 0.95], dtype=np.float64)
        logits = prob_to_logit(probabilities)
        np.testing.assert_allclose(sigmoid(logits), probabilities, atol=1e-9)
        # 边界值被夹住, 不会产生 inf。
        extreme = prob_to_logit(np.asarray([0.0, 1.0], dtype=np.float64))
        self.assertTrue(bool(np.all(np.isfinite(extreme))))
        self.assertLess(extreme[0], 0.0)
        self.assertGreater(extreme[1], 0.0)


class TestIsotonicCalibrator(unittest.TestCase):
    """PAVA 等渗回归。"""

    def test_decreasing_input_pools_to_constant(self) -> None:
        conf = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
        labels = np.asarray([1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
        calibrator = IsotonicCalibrator().fit(conf, labels)
        transformed = calibrator.transform(conf)
        # 全局均值 = 3/5 = 0.6, 且输出必须完全相等 (全局池化)。
        np.testing.assert_allclose(transformed, np.full(5, 0.6), atol=1e-12)

    def test_increasing_input_stays_unchanged(self) -> None:
        conf = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
        labels = np.asarray([0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        calibrator = IsotonicCalibrator().fit(conf, labels)
        transformed = calibrator.transform(conf)
        np.testing.assert_allclose(transformed, labels, atol=1e-12)

    def test_output_is_monotone_non_decreasing(self) -> None:
        rng = np.random.default_rng(4242)
        conf = rng.random(500)
        labels = (rng.random(500) < conf ** 2).astype(np.float64)  # 故意做成欠自信
        calibrator = IsotonicCalibrator().fit(conf, labels)
        grid = np.linspace(0.0, 1.0, 257)
        transformed = calibrator.transform(grid)
        differences = np.diff(transformed)
        self.assertTrue(bool(np.all(differences >= -1e-12)))

    def test_weighted_pooling(self) -> None:
        # 两个块: conf=0.2 有 4 个样本 (3 正 1 负) -> 0.75
        #         conf=0.8 有 4 个样本 (1 正 3 负) -> 0.25
        # 0.75 > 0.25 违序 -> 合并为加权平均 (3 + 1) / 8 = 0.5
        conf = np.asarray([0.2] * 4 + [0.8] * 4, dtype=np.float64)
        labels = np.asarray([1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        calibrator = IsotonicCalibrator().fit(conf, labels)
        np.testing.assert_allclose(calibrator.transform(conf), np.full(8, 0.5), atol=1e-12)

    def test_transform_clamps_outside_range(self) -> None:
        conf = np.asarray([0.3, 0.5, 0.7], dtype=np.float64)
        labels = np.asarray([1.0, 1.0, 1.0], dtype=np.float64)
        calibrator = IsotonicCalibrator().fit(conf, labels)
        transformed = calibrator.transform(np.asarray([0.0, 1.0], dtype=np.float64))
        # np.interp 的默认行为: 超出区间用端点值。
        np.testing.assert_allclose(transformed, [1.0, 1.0], atol=1e-12)

    def test_empty_fit_transform_is_identity(self) -> None:
        empty = np.zeros((0,), dtype=np.float64)
        calibrator = IsotonicCalibrator().fit(empty, empty)
        self.assertEqual(calibrator.transform(empty).shape, (0,))
        probe = np.asarray([0.25, 0.75], dtype=np.float64)
        np.testing.assert_allclose(calibrator.transform(probe), probe, atol=1e-12)

    def test_single_sample(self) -> None:
        conf = np.asarray([0.4], dtype=np.float64)
        labels = np.asarray([1.0], dtype=np.float64)
        calibrator = IsotonicCalibrator().fit(conf, labels)
        np.testing.assert_allclose(calibrator.transform(conf), [1.0], atol=1e-12)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            IsotonicCalibrator().fit(np.zeros(3), np.zeros(4))


class TestCalibrationIntegration(unittest.TestCase):
    """把校准器用在合成数据上: 只验证接口契约, 不断言"一定变好"。"""

    def test_isotonic_and_temperature_run_on_synthetic_errors(self) -> None:
        rng = np.random.default_rng(2026)
        confidence = rng.uniform(0.4, 0.99, size=300)
        errors = np.abs(rng.normal(0.0, 3.0 * (1.0 - confidence) + 0.3, size=300))
        correct = binarize_by_error(errors, threshold=2.0).astype(np.float64)

        logits = prob_to_logit(confidence)
        temperature_scaler = TemperatureScaler().fit(logits, correct)
        temperature_probabilities = temperature_scaler.transform(logits)
        self.assertEqual(temperature_probabilities.shape, (300,))
        self.assertTrue(bool(np.all(np.isfinite(temperature_probabilities))))

        isotonic = IsotonicCalibrator().fit(confidence, correct)
        isotonic_probabilities = isotonic.transform(confidence)
        self.assertEqual(isotonic_probabilities.shape, (300,))
        self.assertTrue(bool(np.all(np.isfinite(isotonic_probabilities))))
        self.assertTrue(bool(np.all(isotonic_probabilities >= 0.0)))
        self.assertTrue(bool(np.all(isotonic_probabilities <= 1.0)))

        # 两个校准器都应该是合法的概率输出, 因此 Brier / NLL 都是有限值。
        self.assertTrue(math.isfinite(brier_score(temperature_probabilities, correct)))
        self.assertTrue(math.isfinite(negative_log_likelihood(temperature_probabilities, correct)))
        self.assertTrue(math.isfinite(brier_score(isotonic_probabilities, correct)))
        self.assertTrue(math.isfinite(negative_log_likelihood(isotonic_probabilities, correct)))


if __name__ == "__main__":
    unittest.main()
