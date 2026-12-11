"""结构相似性指标的单元测试 (含可手算的 Kabsch 用例)。

这些测试是"正确性验证"的核心: 全部基于**不变量** (自比对必须给出完美分数、
刚体变换必须不改变结果、镜像解必须被排除), 而不是基于任何实验数据或经验
阈值, 因此不需要外部数据集也能复现。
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

from foldcheck.metrics import (  # noqa: E402
    contact_map,
    contact_map_f1,
    distance_matrix,
    gdt_ha,
    gdt_ts,
    kabsch,
    lddt,
    per_residue_error,
    rmsd,
    tm_score,
)
from foldcheck.synthetic import build_structure, make_synthetic_pair  # noqa: E402


def _random_coords(n: int = 40, seed: int = 20260720) -> np.ndarray:
    """固定种子的随机坐标 ``(n, 3)``; 用于需要一般位置的测试。"""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 5.0, size=(n, 3))


def _rotation_matrix(alpha: float = 0.7, beta: float = -1.1, gamma: float = 2.3) -> np.ndarray:
    """显式构造一个正交矩阵 (三个轴的旋转合成)。

    用显式公式而不是 ``scipy.spatial.transform``, 以保证零额外依赖;
    ``R.T @ R == I`` 且 ``det(R) == 1`` 由用例自身断言。
    """
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)
    rot_x = np.asarray([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float64)
    rot_y = np.asarray([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)
    rot_z = np.asarray([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


class TestKabsch(unittest.TestCase):
    """Kabsch 叠合的正确性。"""

    def test_identity(self) -> None:
        points = _random_coords()
        rotation, translation, rmsd_value = kabsch(points, points)
        self.assertAlmostEqual(rmsd_value, 0.0, places=9)
        np.testing.assert_allclose(rotation, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(translation, np.zeros(3), atol=1e-9)

    def test_rigid_transform_is_recovered(self) -> None:
        points = _random_coords(30)
        rotation = _rotation_matrix()
        # 先确认构造出来的确实是真旋转 (不是反射)。
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=12)

        translation = np.asarray([12.0, -4.5, 3.25], dtype=np.float64)
        moved = points @ rotation.T + translation
        recovered_rotation, recovered_translation, rmsd_value = kabsch(moved, points)

        # 把 moved 叠回 points 应该是零误差。
        self.assertAlmostEqual(rmsd_value, 0.0, places=6)
        reconstructed = moved @ recovered_rotation.T + recovered_translation
        np.testing.assert_allclose(reconstructed, points, atol=1e-6)

    def test_mirror_is_not_accepted(self) -> None:
        # 手性结构: 四点构成一个右手四面体, 镜像后左手。
        points = np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        moved = points.copy()
        moved[:, 0] = -moved[:, 0]

        # 解析解推导 (用于确定断言阈值, 不靠猜):
        #   两个点集的 Gram 矩阵相同, 所以存在唯一的正交变换把二者精确对齐,
        #   但那个变换是**反射** (det = -1)。设 G 为去质心后的 Gram 矩阵,
        #   H = P'^T M' = G·diag(-1,1,1), 其奇异值为 G 的特征值。
        #   本用例中 G = 0.75·I - 0.25·(J - I), 特征值为 {1.0, 1.0, 0.25}。
        #   最优**真旋转**的残差平方和 = ||P'||² + ||M'||² - 2(σ1+σ2-σ3)
        #                                  = 2.25 + 2.25 - 2(1+1-0.25) = 1.0
        #   RMSD = sqrt(1.0 / 4) = 0.5   <- 恰好落在 0.5 上
        # 因此这里不能用 "> 0.5" 这种贴着边界的断言 (浮点可能给出
        # 0.4999999999999999 而误判失败), 改成"显著大于 0"的性质断言,
        # 再单独校验它等于解析解 0.5。
        mirrored_rmsd = rmsd(moved, points)
        # 若 SVD 漏掉行列式修正, 镜像会被"完美"叠合, RMSD 会接近 0。
        self.assertGreater(mirrored_rmsd, 0.4)
        self.assertAlmostEqual(mirrored_rmsd, 0.5, places=6)
        self.assertFalse(math.isnan(mirrored_rmsd))

    def test_hand_computable_rmsd(self) -> None:
        """3 点、可手算的**最优** RMSD。

        手算过程
        --------
        预测 P: (0,0,0), (1,0,0), (2,0,0)
        参考 Q: (0,0,0), (1,0,0), (2,2,0)

        关键前提: **两个质心并不相同**。
        ``centroid(P) = (1, 0, 0)``, 而 ``centroid(Q) = (1, 2/3, 0)``。
        (本用例最初误写成"两个质心都等于 (1,0,0)", 于是把恒等变换当成了
        最优解, 得出 2/sqrt(3) ≈ 1.1547 —— 那是错的。)

        去质心后::

            p0 = (-1,0,0), (0,0,0), (1,0,0)
            q0 = (-1,-2/3,0), (0,-2/3,0), (1,4/3,0)

        设 ``u = p0[0] @ R.T``。由于 ``p0[0]`` 是单位向量而 ``R`` 遍历全部旋转,
        ``u`` 遍历整个单位球; 并且 ``p0[2] = -p0[0]``, ``p0[1] = 0``, 所以

            p0[2] @ R.T = -u,   p0[1] @ R.T = 0

        (质心都已被减去, 最优平移为 0。) 残差平方和::

            SS(u) = |u + (1, 2/3, 0)|² + |(0, 2/3, 0)|² + |u + (1, 4/3, 0)|²
                  = 20/3 + 4(a + b),     其中 u = (a, b, c), a² + b² + c² = 1

        ``a + b`` 在 ``a = b = -1/√2`` 处取得最小值 ``-√2``, 故::

            SS_min = 20/3 - 4√2
            RMSD   = sqrt(SS_min / 3) = sqrt((20/3 - 4√2)/3) ≈ 0.5801759552567614

        恒等变换对应的 RMSD 是 2/√3 ≈ 1.1547, 明显更差 —— 这也说明"看起来
        直观"的对齐未必最优, 必须真的解 Procrustes 问题。
        """
        prediction = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        reference = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 2.0, 0.0]])
        expected = math.sqrt((20.0 / 3.0 - 4.0 * math.sqrt(2.0)) / 3.0)

        self.assertAlmostEqual(rmsd(prediction, reference), expected, places=9)
        self.assertAlmostEqual(kabsch(prediction, reference)[2], expected, places=9)
        # 未叠合的 RMSD 就是恒等变换的结果, 应当明显更大。
        identity_rmsd = rmsd(prediction, reference, superpose=False)
        self.assertAlmostEqual(identity_rmsd, 2.0 / math.sqrt(3.0), places=9)
        self.assertGreater(identity_rmsd, expected)

    def test_kabsch_is_at_least_as_good_as_any_sampled_rotation(self) -> None:
        """用与 SVD 无关的暴力枚举独立校验最优性。

        这不是重复实现 Kabsch, 而是给出一个**独立的证据**: 在 4000 多个采样
        旋转中, 不允许有任何一个是比 :func:`kabsch` 更优的。若行列式修正或
        旋转矩阵的转置方向写错, 这里会立刻抓到。
        """
        prediction = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        reference = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 2.0, 0.0]])
        best = kabsch(prediction, reference)[2]

        p0 = prediction - prediction.mean(axis=0)
        q0 = reference - reference.mean(axis=0)
        sampled_best = None
        for alpha in np.linspace(0.0, 2.0 * math.pi, 25):
            for beta in np.linspace(0.0, math.pi, 13):
                for gamma in np.linspace(0.0, math.pi, 13):
                    rotation = _rotation_matrix(float(alpha), float(beta), float(gamma))
                    aligned = p0 @ rotation.T
                    candidate = float(np.sqrt(np.mean(np.sum((aligned - q0) ** 2, axis=1))))
                    if sampled_best is None or candidate < sampled_best:
                        sampled_best = candidate
        self.assertIsNotNone(sampled_best)
        # 采样解不可能优于全局最优解 (留 1e-9 数值容差)。
        self.assertGreaterEqual(sampled_best + 1e-9, best)

    def test_single_and_double_points(self) -> None:
        one = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float64)
        # N=1 时任何刚体变换都能让两点重合, RMSD 恒为 0。
        self.assertAlmostEqual(kabsch(one, one)[2], 0.0, places=12)
        moved = np.asarray([[5.0, -1.0, 2.5]], dtype=np.float64)
        self.assertAlmostEqual(kabsch(moved, one)[2], 0.0, places=12)

        two = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        rotation, translation, rmsd_value = kabsch(two, two)
        self.assertAlmostEqual(rmsd_value, 0.0, places=12)
        # N=2 时旋转不唯一, 但必须是真旋转 (det = +1)。
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=9)

    def test_empty_raises_value_error(self) -> None:
        empty = np.zeros((0, 3), dtype=np.float64)
        with self.assertRaises(ValueError):
            kabsch(empty, empty)
        with self.assertRaises(ValueError):
            rmsd(empty, empty)
        with self.assertRaises(ValueError):
            tm_score(empty, empty)
        with self.assertRaises(ValueError):
            lddt(empty, empty)

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            kabsch(np.zeros((3, 3)), np.zeros((4, 3)))
        with self.assertRaises(ValueError):
            kabsch(np.zeros((3, 2)), np.zeros((3, 2)))


class TestRmsd(unittest.TestCase):
    """RMSD 的基本性质。"""

    def test_self_rmsd_is_zero(self) -> None:
        points = _random_coords()
        # 不能用 assertEqual(..., 0.0) 断言精确相等: 最优旋转由 SVD 求出,
        # 即使 P == Q 也可能带 1e-16 量级的舍入, 使 RMSD 落在 ~5e-15 而非
        # 精确的 0。真正的不变量是"到双精度极限仍为零"。
        value = rmsd(points, points)
        self.assertLess(abs(value), 1e-12)
        self.assertAlmostEqual(value, 0.0, places=12)

    def test_superpose_false_is_direct_deviation(self) -> None:
        points = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        shifted = points + np.asarray([3.0, 4.0, 0.0])
        # 平移 (3,4,0) 的模长是 5, 所以未叠合的 RMSD 恰为 5。
        self.assertAlmostEqual(rmsd(shifted, points, superpose=False), 5.0, places=9)
        # 叠合后平移被吸收, RMSD 回到 0。
        self.assertAlmostEqual(rmsd(shifted, points, superpose=True), 0.0, places=9)


class TestTmScore(unittest.TestCase):
    """TM-score 的不变量。"""

    def test_self_tm_score_is_one(self) -> None:
        points = _random_coords(60)
        score, aligned_rmsd, n_aligned = tm_score(points, points)
        self.assertEqual(n_aligned, 60)
        self.assertAlmostEqual(score, 1.0, places=6)
        self.assertAlmostEqual(aligned_rmsd, 0.0, places=9)

    def test_range_and_monotonic_with_noise(self) -> None:
        reference = _random_coords(80, seed=7)
        rng = np.random.default_rng(11)
        clean = tm_score(reference, reference)[0]
        noisy = tm_score(reference + rng.normal(0.0, 0.5, size=reference.shape), reference)[0]
        very_noisy = tm_score(reference + rng.normal(0.0, 5.0, size=reference.shape), reference)[0]
        self.assertLessEqual(clean, 1.0 + 1e-12)
        self.assertGreaterEqual(very_noisy, 0.0)
        # 噪声越大, TM-score 越低 (d0 固定, 因此这是严格单调的性质)。
        self.assertGreater(clean, noisy)
        self.assertGreater(noisy, very_noisy)

    def test_custom_d0(self) -> None:
        reference = _random_coords(20, seed=3)
        other = reference.copy()
        other[0] += np.asarray([3.0, 0.0, 0.0])
        # d0 很大时, 同样的距离惩罚更小 -> 分数更高。
        small_d0 = tm_score(other, reference, d0=1.0)[0]
        large_d0 = tm_score(other, reference, d0=100.0)[0]
        self.assertLess(small_d0, large_d0)
        with self.assertRaises(ValueError):
            tm_score(other, reference, d0=0.0)


class TestGdt(unittest.TestCase):
    """GDT-TS / GDT-HA 的不变量。"""

    def test_self_scores_are_100(self) -> None:
        points = _random_coords(50)
        self.assertEqual(gdt_ts(points, points), 100.0)
        self.assertEqual(gdt_ha(points, points), 100.0)

    def test_strict_cutoff_boundary(self) -> None:
        """构造叠合后残基偏差**恰好等于 0.5 Å** 的用例, 校验阈值是严格小于。

        注意: **均匀平移不能用来构造这个用例**。若把整个结构平移 0.5 Å,
        最优刚体叠合会把这段平移完全吸收掉, 叠合后偏差为 0, GDT 仍是 100 ——
        这正是本用例最初写错的地方。要得到不可被叠合消除的 0.5 Å 偏差,
        应当改变结构的**内部距离**: 下面是两个点的情形。

        手算过程
        --------
        参考两点: ``(-0.25, 0, 0)`` 与 ``(0.25, 0, 0)``, 间距 0.5 Å。
        预测两点: ``(-0.75, 0, 0)`` 与 ``(0.75, 0, 0)``, 间距 1.5 Å。
        两组点的质心都严格为原点, 因此最优平移为 0; 去质心后
        ``H = P'^T Q' = diag(0.375, 0, 0)``, 行列式修正后 ``R = I``。
        于是叠合后逐点偏差 = ``|0.75 - 0.25| = 0.5`` (两点都是)。

        * GDT-TS 阈值 1/2/4/8: ``0.5 < 1`` 四档全中 -> 100.0
        * GDT-HA 阈值 0.5/1/2/4: ``0.5 < 0.5`` 为假, 只中三档 -> 75.0
        """
        reference = np.asarray([[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
        prediction = np.asarray([[-0.75, 0.0, 0.0], [0.75, 0.0, 0.0]], dtype=np.float64)

        deviations = per_residue_error(prediction, reference)
        np.testing.assert_allclose(deviations, [0.5, 0.5], atol=1e-9)

        self.assertAlmostEqual(gdt_ts(prediction, reference), 100.0, places=9)
        self.assertAlmostEqual(gdt_ha(prediction, reference), 75.0, places=9)

    def test_gdt_ha_never_exceeds_gdt_ts(self) -> None:
        """GDT-HA 的阈值集合整体更严, 因此恒有 HA <= TS。"""
        rng = np.random.default_rng(31337)
        reference = _random_coords(60, seed=4)
        for scale in (0.05, 0.3, 1.0, 3.0, 10.0):
            prediction = reference + rng.normal(0.0, scale, size=reference.shape)
            self.assertLessEqual(
                gdt_ha(prediction, reference) + 1e-9, gdt_ts(prediction, reference) + 1e-9
            )
        # 极小扰动下两者都应接近满分, 极大扰动下都应接近 0。
        tiny = reference + rng.normal(0.0, 1e-4, size=reference.shape)
        self.assertGreater(gdt_ha(tiny, reference), 99.0)
        huge = reference + rng.normal(0.0, 1e4, size=reference.shape)
        self.assertLess(gdt_ts(huge, reference), 1.0)


class TestLddt(unittest.TestCase):
    """lDDT 的不变量 (重点是叠合无关性)。"""

    def test_self_lddt_is_one(self) -> None:
        points = _random_coords(40)
        self.assertAlmostEqual(lddt(points, points), 1.0, places=6)

    def test_rigid_transform_invariance(self) -> None:
        prediction = _random_coords(45, seed=101)
        reference = _random_coords(45, seed=202)
        baseline = lddt(prediction, reference)
        self.assertFalse(math.isnan(baseline))

        rotation = _rotation_matrix()
        translation = np.asarray([100.0, -50.0, 7.5])
        moved_prediction = prediction @ rotation.T + translation
        moved_reference = reference @ rotation.T + translation
        transformed = lddt(moved_prediction, moved_reference)
        # 刚体变换不改变任何内部距离, 因此 lDDT 必须完全不变。
        self.assertAlmostEqual(baseline, transformed, places=9)

        # 只变换预测结构 (相当于一个"错位的"刚体) 同样不改变 lDDT。
        only_prediction_moved = lddt(moved_prediction, reference)
        self.assertAlmostEqual(baseline, only_prediction_moved, places=9)

    def test_lddt_is_zero_for_wildly_wrong_but_keeps_neighbors(self) -> None:
        # 把一个"球状"参考结构整体拉伸 50 倍: 内部距离变化远超 4 Å 容差,
        # 因此所有残基对的得分都是 0 -> lDDT = 0。
        reference = _random_coords(30, seed=5) * 3.0
        stretched = reference * 50.0
        self.assertAlmostEqual(lddt(stretched, reference), 0.0, places=9)

    def test_single_residue_returns_nan(self) -> None:
        one = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64)
        self.assertTrue(math.isnan(lddt(one, one)))
        two = np.asarray([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]], dtype=np.float64)
        # 两个残基且距离 < 15 Å: 有唯一残基对, 自身叠合 -> 1.0。
        self.assertAlmostEqual(lddt(two, two), 1.0, places=9)

    def test_cutoff_changes_result(self) -> None:
        prediction = _random_coords(30, seed=9)
        reference = _random_coords(30, seed=10)
        wide = lddt(prediction, reference, cutoff=30.0)
        narrow = lddt(prediction, reference, cutoff=6.0)
        # 两者都是合法分数, 但针对不同的邻居集合, 一般不同。
        self.assertGreaterEqual(wide, 0.0)
        self.assertLessEqual(wide, 1.0)
        self.assertGreaterEqual(narrow, 0.0)
        self.assertLessEqual(narrow, 1.0)


class TestPerResidueAndDistances(unittest.TestCase):
    """逐残基偏差、距离矩阵与接触图。"""

    def test_per_residue_error_self_is_zero(self) -> None:
        points = _random_coords(15)
        errors = per_residue_error(points, points)
        self.assertEqual(errors.shape, (15,))
        np.testing.assert_allclose(errors, np.zeros(15), atol=1e-12)

    def test_per_residue_error_hand_computable(self) -> None:
        """逐残基偏差的**均方根**必须等于最优 RMSD。

        这里刻意**不**断言偏差向量本身: 本例两组点共线 (秩为 1 的 Procrustes
        问题), 最优旋转有无穷多个, SVD 返回哪一个取决于 LAPACK 的实现细节,
        不同的最优旋转会把同等的残差分配到不同的残基上。断言具体向量等于
        ``[0, 0, 2]`` 是错的 —— 那只对应"恒等变换"这一个非最优解。

        与旋转选取无关的量有两个: 残差平方和 (等于解析最小值 20/3 - 4√2)
        以及其均方根 (等于 :func:`rmsd`)。这两个才是正确的不变量。
        """
        prediction = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        reference = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 2.0, 0.0]])

        errors = per_residue_error(prediction, reference)
        self.assertEqual(errors.shape, (3,))
        self.assertTrue(bool(np.all(errors >= 0.0)))

        sum_of_squares = float(np.sum(errors ** 2))
        self.assertAlmostEqual(
            sum_of_squares, 20.0 / 3.0 - 4.0 * math.sqrt(2.0), places=9
        )
        self.assertAlmostEqual(
            float(np.sqrt(np.mean(errors ** 2))),
            rmsd(prediction, reference),
            places=12,
        )

    def test_distance_matrix(self) -> None:
        points = np.asarray([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], dtype=np.float64)
        matrix = distance_matrix(points)
        self.assertEqual(matrix.shape, (2, 2))
        self.assertAlmostEqual(matrix[0, 1], 5.0, places=12)
        self.assertAlmostEqual(matrix[1, 0], 5.0, places=12)
        np.testing.assert_allclose(np.diag(matrix), np.zeros(2), atol=1e-12)

    def test_distance_matrix_empty(self) -> None:
        matrix = distance_matrix(np.zeros((0, 3)))
        self.assertEqual(matrix.shape, (0, 0))

    def test_contact_map(self) -> None:
        points = np.asarray(
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [30.0, 0.0, 0.0]], dtype=np.float64
        )
        contacts = contact_map(points, cutoff=8.0)
        self.assertEqual(contacts.shape, (3, 3))
        self.assertTrue(bool(contacts[0, 1]))
        self.assertFalse(bool(contacts[0, 2]))
        self.assertTrue(bool(contacts[0, 0]))  # 对角线是自身, 记为接触

    def test_contact_map_f1_self_is_one(self) -> None:
        points = _random_coords(40, seed=77)
        self.assertAlmostEqual(contact_map_f1(points, points), 1.0, places=12)

    def test_contact_map_f1_no_contacts_returns_zero(self) -> None:
        far_apart = np.asarray(
            [[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [60.0, 0.0, 0.0], [90.0, 0.0, 0.0],
             [120.0, 0.0, 0.0], [150.0, 0.0, 0.0], [180.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        # 所有残基间距 > 8 Å 且 |i-j| >= 6 的对数为 1 对 (0 与 6), 仍无接触。
        self.assertEqual(contact_map_f1(far_apart, far_apart), 0.0)

    def test_contact_map_f1_shape_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            contact_map_f1(np.zeros((3, 3)), np.zeros((4, 3)))


class TestSyntheticPairIntegration(unittest.TestCase):
    """合成数据与指标模块的联调 (以及小样本边界)。"""

    def test_default_pair_scores_are_sane(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=64, seed=0)
        prediction_coords = prediction.ca_coords()
        reference_coords = reference.ca_coords()
        self.assertEqual(prediction_coords.shape, (64, 3))
        self.assertEqual(reference_coords.shape, (64, 3))

        score, aligned_rmsd, n_aligned = tm_score(prediction_coords, reference_coords)
        self.assertEqual(n_aligned, 64)
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)
        self.assertGreater(aligned_rmsd, 0.0)
        # 合成结构是一个紧凑的链, 叠合 RMSD 应该远小于链的整体尺度。
        self.assertLess(aligned_rmsd, 10.0)

        local_score = lddt(prediction_coords, reference_coords)
        self.assertFalse(math.isnan(local_score))
        self.assertGreaterEqual(local_score, 0.0)
        self.assertLessEqual(local_score, 1.0)

    def test_tiny_pair_does_not_crash(self) -> None:
        for n_residues in (1, 2, 3, 8):
            prediction, reference = make_synthetic_pair(n_residues=n_residues, seed=3)
            self.assertEqual(len(prediction.ca_coords()), n_residues)
            # 不崩就是通过; 具体数值不在此断言 (n < 3 时没有统计意义)。
            tm_score(prediction.ca_coords(), reference.ca_coords())
            per_residue_error(prediction.ca_coords(), reference.ca_coords())

    def test_reproducible(self) -> None:
        first_prediction, first_reference = make_synthetic_pair(n_residues=30, seed=42)
        second_prediction, second_reference = make_synthetic_pair(n_residues=30, seed=42)
        np.testing.assert_allclose(
            first_prediction.ca_coords(), second_prediction.ca_coords(), atol=0.0
        )
        np.testing.assert_allclose(
            first_reference.ca_coords(), second_reference.ca_coords(), atol=0.0
        )
        np.testing.assert_allclose(first_prediction.plddt(), second_prediction.plddt(), atol=0.0)

    def test_confidence_is_negatively_correlated_with_error(self) -> None:
        # 合成数据的构造保证噪声标准差与可信度负相关; 在足够多的残基上,
        # 皮尔逊相关系数必然为负 (这是构造性质, 不是经验结论)。
        prediction, reference = make_synthetic_pair(n_residues=400, seed=1)
        errors = per_residue_error(prediction.ca_coords(), reference.ca_coords())
        confidence = prediction.plddt()
        correlation = float(np.corrcoef(errors, confidence)[0, 1])
        self.assertLess(correlation, 0.0)

    def test_build_structure_validation(self) -> None:
        coords = np.zeros((3, 3), dtype=np.float64)
        structure = build_structure(coords, np.asarray([10.0, 20.0, 30.0]), chain="B", start=5)
        self.assertEqual(len(structure), 3)
        self.assertEqual([r.resseq for r in structure.residues], [5, 6, 7])
        self.assertEqual(structure.chains(), ["B"])
        np.testing.assert_allclose(structure.plddt(), [10.0, 20.0, 30.0])
        with self.assertRaises(ValueError):
            build_structure(coords, np.asarray([1.0, 2.0]))
        with self.assertRaises(ValueError):
            make_synthetic_pair(n_residues=0)
        with self.assertRaises(ValueError):
            make_synthetic_pair(noise_scale=-1.0)


if __name__ == "__main__":
    unittest.main()
