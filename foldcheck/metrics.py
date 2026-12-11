"""结构相似性指标: RMSD / TM-score / GDT-TS / GDT-HA / lDDT / 接触图。

全部用纯 ``numpy`` 实现, 不依赖 Biopython / SciPy / scikit-learn。

本模块的所有函数都假定输入是**已经一一对应的** Cα (或全原子) 坐标矩阵
``(N, 3)``, 即 ``P[i]`` 与 ``Q[i]`` 是同一个残基。序列无关的对应关系搜索
(如 TM-align 的动态规划) **不在本模块范围内**, 详见 :func:`tm_score` 的
说明。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

__all__ = [
    "kabsch",
    "rmsd",
    "tm_score",
    "gdt_ts",
    "gdt_ha",
    "lddt",
    "per_residue_error",
    "distance_matrix",
    "contact_map",
    "contact_map_f1",
]


def _as_coord_matrix(coords, name: str) -> np.ndarray:
    """把输入规整成 ``(N, 3)`` 的 ``float64`` 矩阵, 并校验形状。"""
    array = np.asarray(coords, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(
            "{0} 必须是 (N, 3) 的坐标矩阵, 实际形状为 {1}".format(name, array.shape)
        )
    return array


def _validate_pair(P, Q) -> Tuple[np.ndarray, np.ndarray]:
    """校验两个坐标矩阵形状一致且非空。"""
    p = _as_coord_matrix(P, "P")
    q = _as_coord_matrix(Q, "Q")
    if p.shape != q.shape:
        raise ValueError(
            "P 与 Q 的形状必须一致, 实际为 {0} 与 {1}".format(p.shape, q.shape)
        )
    if p.shape[0] == 0:
        raise ValueError("P 与 Q 都不能为空 (N=0 时无法计算叠合)")
    return p, q


def kabsch(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Kabsch 算法: 求把 ``P`` 最优叠合到 ``Q`` 上的刚体变换。

    Parameters
    ----------
    P, Q:
        一一对应的坐标矩阵, 形状均为 ``(N, 3)``, ``N >= 1``。

    Returns
    -------
    (R, t, rmsd_value)
        * ``R``: ``(3, 3)`` 旋转矩阵, 满足 ``P @ R.T + t ≈ Q``;
        * ``t``: ``(3,)`` 平移向量;
        * ``rmsd_value``: 叠合之后的 RMSD (单位与输入坐标一致, Å)。

    Raises
    ------
    ValueError
        ``N == 0``, 或形状不是 ``(N, 3)``, 或 ``P``/``Q`` 形状不一致。

    Notes
    -----
    算法 (Kabsch 1976):

    1. 去质心: ``P0 = P - mean(P)``, ``Q0 = Q - mean(Q)``;
    2. 协方差矩阵 ``H = P0.T @ Q0`` (3x3);
    3. ``U, S, Vt = svd(H)``;
    4. 行列式修正: ``d = sign(det(Vt.T @ U.T))``, 于是
       ``R = Vt.T @ diag([1, 1, d]) @ U.T``;
    5. ``t = mean(Q) - R @ mean(P)``。

    第 4 步的行列式修正是必须的: 不加修正时 SVD 可能给出 det = -1 的
    **镜像**解 (反射), 那会把一个手性相反的结构也叠合得"完美", 从而虚高
    相似性指标。加上 ``d`` 之后 ``R`` 恒为真旋转 (det = +1)。

    ``N < 3`` 时 SVD 依然有定义, 因此本实现允许 ``N = 1, 2``;
    此时旋转矩阵不唯一 (任取一个合法解), 但叠合 RMSD 仍然正确:
    ``N = 1`` 时 RMSD 恒为 0。质心除法永远是除以 ``N >= 1``, 不会除零。
    """
    p, q = _validate_pair(P, Q)
    n = p.shape[0]

    centroid_p = p.mean(axis=0)
    centroid_q = q.mean(axis=0)
    p0 = p - centroid_p
    q0 = q - centroid_q

    # N == 1 时 H 是零矩阵, svd 仍然合法并返回单位正交阵。
    h = p0.T @ q0
    u, _s, vt = np.linalg.svd(h)
    # np.linalg.det(...) 对 3x3 是精确的; sign(0) 记为 +1, 因为零行列式只会在
    # 退化构型 (全部点共线且 N<=1) 时出现, 此时任意旋转都等价。
    det = float(np.linalg.det(vt.T @ u.T))
    d = 1.0 if det >= 0.0 else -1.0
    correction = np.diag(np.asarray([1.0, 1.0, d], dtype=np.float64))
    rotation = vt.T @ correction @ u.T
    translation = centroid_q - rotation @ centroid_p

    aligned = p @ rotation.T + translation
    diff = aligned - q
    rmsd_value = float(math.sqrt(float(np.sum(diff * diff)) / float(n)))
    return rotation, translation, rmsd_value


def rmsd(P: np.ndarray, Q: np.ndarray, superpose: bool = True) -> float:
    """一一对应坐标之间的 RMSD。

    Parameters
    ----------
    P, Q:
        ``(N, 3)`` 坐标矩阵。
    superpose:
        ``True`` (默认) 先用 :func:`kabsch` 做最优刚体叠合再算 RMSD;
        ``False`` 则直接按输入坐标算 (不叠合)。

    Returns
    -------
    float
        RMSD 值 (Å); ``kabsch`` 已经把 N=0 的情况判为 ``ValueError``。
    """
    p, q = _validate_pair(P, Q)
    if superpose:
        return kabsch(p, q)[2]
    diff = p - q
    return float(math.sqrt(float(np.sum(diff * diff)) / float(p.shape[0])))


def _d0(length: int) -> float:
    """TM-score 的长度归一化因子 ``d0``。

    ``d0 = 1.24 * cbrt(L - 15) - 1.8``, 并下夹到 0.5 Å。
    ``L = 15`` 时公式给出 -1.8, ``L < 15`` 时 ``cbrt`` 的自变量为负
    (numpy 的 ``cbrt`` 对负数返回负实根, 不会产生 nan), 因此必须用
    ``max(d0, 0.5)`` 兜底。
    """
    raw = 1.24 * float(np.cbrt(float(length) - 15.0)) - 1.8
    return max(raw, 0.5)


def tm_score(
    P: np.ndarray,
    Q: np.ndarray,
    d0: Optional[float] = None,
) -> Tuple[float, float, int]:
    """TM-score (Zhang & Skolnick 2004), 按残基一一对应计算。

    Parameters
    ----------
    P, Q:
        ``(N, 3)`` 坐标矩阵, ``P[i]`` 与 ``Q[i]`` 对应同一个残基。
        ``Q`` 被视为**参考结构** (reference)。
    d0:
        长度归一化因子; 为 ``None`` 时用 ``d0 = 1.24 * cbrt(L - 15) - 1.8``,
        并下夹到 0.5 Å, 其中 ``L`` 是对齐长度 (= ``N``)。

    Returns
    -------
    (tm, rmsd_aligned, n_aligned)
        ``tm`` 为 TM-score (0-1 之间), ``rmsd_aligned`` 是叠合后 RMSD,
        ``n_aligned`` 是参与计算的残基对数 (即 ``N``)。

    Notes
    -----
    定义::

        TM-score = max over alignment of (1 / L_ref) * sum_i 1 / (1 + (d_i / d0)^2)

    其中 ``d_i`` 是叠合后第 i 个残基对的欧氏距离, ``L_ref`` 是参考结构的
    长度, 本实现取 ``L_ref = N`` (即参与对齐的残基数)。

    **本实现的简化假设** (务必在引用结果时说明):

    1. 只做**残基一一对应**的打分, 不做 TM-align 那种"序列无关的比对搜索"
       (动态规划 + 迭代扩展)。因此当预测与参考的残基编号已经对齐、且两者
       长度一致时, 本实现与官方 TM-score 的定义一致; 当存在插入/缺失时,
       本实现不会去寻找更优的对应关系, 结果会**低于或等于**官方实现。
    2. 只按 ``P -> Q`` 一个方向打分, **不**取正反两次的较大值。官方
       TM-score 程序在两条序列长度差异较大时会同时算两个方向, 本实现刻意
       保持单方向, 使数值可解释、可复现。
    3. 不做长度归一化的 ``L_ref`` 选择逻辑, 恒用 ``N``。

    自比对时 ``d_i`` 恒为 0, 于是每一项都是 1, 和 = N, 故
    ``tm_score(P, P) == 1.0`` (浮点意义下精确)。
    """
    p, q = _validate_pair(P, Q)
    n = int(p.shape[0])
    length = n
    if d0 is None:
        d0_value = _d0(length)
    else:
        d0_value = float(d0)
        if d0_value <= 0.0:
            raise ValueError("d0 必须为正数, 实际为 {0}".format(d0_value))

    _rotation, _translation, rmsd_aligned = kabsch(p, q)
    aligned = p @ _rotation.T + _translation
    diff = aligned - q
    squared = np.sum(diff * diff, axis=1)
    per_residue = 1.0 / (1.0 + squared / (d0_value * d0_value))
    score = float(np.sum(per_residue) / float(n))
    return score, float(rmsd_aligned), n


def _gdt(P: np.ndarray, Q: np.ndarray, cutoffs: Tuple[float, ...]) -> float:
    """GDT 系列指标的共用实现: 叠合后统计各阈值内的残基比例, 取平均乘 100。"""
    p, q = _validate_pair(P, Q)
    rotation, translation, _rmsd_value = kabsch(p, q)
    aligned = p @ rotation.T + translation
    deviations = np.sqrt(np.sum((aligned - q) ** 2, axis=1))
    fractions = [float(np.mean(deviations < cutoff)) for cutoff in cutoffs]
    return float(np.mean(fractions) * 100.0)


def gdt_ts(
    P: np.ndarray,
    Q: np.ndarray,
    cutoffs: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
) -> float:
    """GDT-TS (Zemla 2003): 1/2/4/8 Å 阈值下正确残基比例的均值, 返回百分数。

    定义: 先用 :func:`kabsch` 做全局叠合, 然后对每个阈值 ``c`` 计算偏差
    ``< c`` 的残基比例, 四个比例取算术平均再乘 100。自比对时恒为 100.0。

    Notes
    -----
    本实现只做**一次**全局叠合; 官方 GDT 程序会对每个阈值重新做一次
    "最优子集叠合", 因此数值可能略有差异 (本实现通常略低)。
    """
    return _gdt(P, Q, tuple(cutoffs))


def gdt_ha(
    P: np.ndarray,
    Q: np.ndarray,
    cutoffs: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> float:
    """GDT-HA: 高精度版本的 GDT, 阈值取 0.5/1/2/4 Å, 返回百分数。

    与 :func:`gdt_ts` 算法完全相同, 只是阈值更严格, 用于区分高精度模型。
    """
    return _gdt(P, Q, tuple(cutoffs))


def lddt(P: np.ndarray, Q: np.ndarray, cutoff: float = 15.0) -> float:
    """lDDT (Mariani et al. 2013): 局部距离差异检验, 返回 0-1。

    Parameters
    ----------
    P:
        预测结构的坐标 ``(N, 3)``。
    Q:
        参考结构的坐标 ``(N, 3)``, 与 ``P`` 一一对应。
    cutoff:
        只考虑参考结构中距离 ``< cutoff`` Å 的残基对 (默认 15 Å)。

    Returns
    -------
    float
        所有"有邻居"残基的局部得分平均值, 范围 0-1; ``N < 2`` 时返回
        ``float('nan')`` (没有任何邻居对, 定义上无意义; 报告层会跳过它)。

    Notes
    -----
    **lDDT 是叠合无关的 (superposition-free)**: 它比较的是结构**内部**的
    距离, 而刚体变换不改变内部距离, 所以本函数**不**做全局叠合。这与
    RMSD / GDT / TM-score 有本质区别, 也是 lDDT 在评估柔性结构或低同源
    目标时更稳健的原因。

    对参考结构中每个满足 ``|i - j| >= 1`` 且距离 ``< cutoff`` 的残基对,
    计算预测距离与参考距离之差的绝对值 ``delta``, 按容差打分::

        delta < 0.5 -> 1.0
        delta < 1.0 -> 0.75
        delta < 2.0 -> 0.5
        delta < 4.0 -> 0.25
        否则        -> 0.0

    每个残基 ``i`` 的得分是它参与的所有残基对的平均分; 一个残基如果**没有
    任何**邻居对, 则按标准做法**跳过** (不计入分母, 也不计入分子); 最终
    结果是所有被计入残基得分的算术平均。

    对全原子输入 (不只是 Cα) 同样适用: 传入什么原子就按什么原子算距离,
    容差定义不变。Cα-only 结构下 lDDT 的解释与官方 CA-lDDT 一致。
    """
    p, q = _validate_pair(P, Q)
    n = int(p.shape[0])
    if n < 2:
        # 单个残基不存在任何残基对, 局部得分没有定义。
        return float("nan")
    if cutoff <= 0.0:
        raise ValueError("cutoff 必须为正数, 实际为 {0}".format(cutoff))

    reference = distance_matrix(q)
    prediction = distance_matrix(p)
    # 排除自身对 (i == j); |i - j| >= 1 由掩码自动保证。
    neighbor_mask = (reference < cutoff) & (~np.eye(n, dtype=bool))
    neighbor_counts = neighbor_mask.sum(axis=1)

    delta = np.abs(prediction - reference)
    # np.digitize(delta, bins) 在默认 right=False 下返回满足
    # bins[idx-1] <= delta < bins[idx] 的 idx, 因此:
    #   idx = 0 -> delta < 0.5
    #   idx = 1 -> 0.5 <= delta < 1.0
    #   idx = 2 -> 1.0 <= delta < 2.0
    #   idx = 3 -> 2.0 <= delta < 4.0
    #   idx = 4 -> delta >= 4.0
    # 容差档位与得分一一对应, 所以直接用长度为 5 的得分表按 idx 取值。
    # 注意 idx 从小到大对应 delta 由小到大, 得分也由高到低, 不能反过来索引。
    bins = np.asarray([0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    score_table = np.asarray([1.0, 0.75, 0.5, 0.25, 0.0], dtype=np.float64)
    indices = np.digitize(delta, bins)
    per_pair = score_table[indices]

    totals = np.where(neighbor_mask, per_pair, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_residue = np.where(
            neighbor_counts > 0,
            totals / np.where(neighbor_counts > 0, neighbor_counts, 1),
            np.nan,
        )
    valid = ~np.isnan(per_residue)
    if not bool(np.any(valid)):
        # 所有残基都没有邻居 (例如所有原子重合在同一位置): 定义上无意义。
        return float("nan")
    return float(np.mean(per_residue[valid]))


def per_residue_error(P: np.ndarray, Q: np.ndarray, superpose: bool = True) -> np.ndarray:
    """叠合后每个残基对的欧氏偏差 ``(N,)``。

    Parameters
    ----------
    P, Q:
        ``(N, 3)`` 坐标矩阵, 一一对应。
    superpose:
        ``True`` (默认) 先做全局刚体叠合; ``False`` 则直接用输入坐标相减。

    Returns
    -------
    numpy.ndarray
        ``(N,)`` ``float64`` 偏差数组 (Å)。这是后续把误差二值化为
        "预测是否正确" 的输入。
    """
    p, q = _validate_pair(P, Q)
    if superpose:
        rotation, translation, _rmsd_value = kabsch(p, q)
        aligned = p @ rotation.T + translation
    else:
        aligned = p
    return np.sqrt(np.sum((aligned - q) ** 2, axis=1))


def distance_matrix(P: np.ndarray) -> np.ndarray:
    """成对欧氏距离矩阵 ``(N, N)``。

    用 ``(a - b)^2 = a^2 + b^2 - 2ab`` 的展开式向量化计算, 并对负的舍入
    误差取 ``maximum(..., 0)``, 再开方 (数值上比三重循环快得多)。
    """
    p = _as_coord_matrix(P, "P")
    squared_norms = np.sum(p * p, axis=1)
    gram = squared_norms[:, None] + squared_norms[None, :] - 2.0 * (p @ p.T)
    # 浮点误差可能让对角线出现 -1e-16 之类的负值。
    np.maximum(gram, 0.0, out=gram)
    return np.sqrt(gram)


def contact_map(P: np.ndarray, cutoff: float = 8.0) -> np.ndarray:
    """接触图 ``(N, N)`` 布尔矩阵: 距离 ``< cutoff`` 记为 ``True``。

    注意对角线 (自身对) 为 ``True``; 需要排除近邻时请在调用方使用
    :func:`contact_map_f1` 的 ``min_sep`` 参数, 或自行加掩码。
    """
    return distance_matrix(P) < float(cutoff)


def contact_map_f1(
    P: np.ndarray,
    Q: np.ndarray,
    cutoff: float = 8.0,
    min_sep: int = 6,
) -> float:
    """接触图 F1 分数, 只统计 ``|i - j| >= min_sep`` 的残基对。

    Parameters
    ----------
    P, Q:
        ``(N, 3)`` 坐标矩阵 (不做叠合: 接触图与刚体变换无关)。
    cutoff:
        接触距离阈值 (Å), 默认 8.0。
    min_sep:
        序列间隔下限, 默认 6 (即忽略 |i-j| < 6 的近邻对, 避免把局部几何
        噪声当成接触)。

    Returns
    -------
    float
        ``F1 = 2PR / (P + R)``, 范围 0-1。
        若两个结构中都不存在满足条件的接触 (分母为 0), 返回 ``0.0``
        (约定为"无可评估内容 -> 不给分"), 并在调用方由样本量检查提示。
    """
    p = _as_coord_matrix(P, "P")
    q = _as_coord_matrix(Q, "Q")
    if p.shape != q.shape:
        raise ValueError(
            "P 与 Q 的形状必须一致, 实际为 {0} 与 {1}".format(p.shape, q.shape)
        )
    n = int(p.shape[0])
    if n == 0:
        return 0.0

    index = np.arange(n)
    separation = np.abs(index[:, None] - index[None, :])
    mask = separation >= int(min_sep)
    # 接触图只在下三角/上三角中有意义, 掩码后矩阵是对称的, 统计量按有序对计。
    pred_contacts = (distance_matrix(p) < float(cutoff)) & mask
    ref_contacts = (distance_matrix(q) < float(cutoff)) & mask

    true_positive = float(np.sum(pred_contacts & ref_contacts))
    false_positive = float(np.sum(pred_contacts & ~ref_contacts))
    false_negative = float(np.sum(~pred_contacts & ref_contacts))
    denominator = 2.0 * true_positive + false_positive + false_negative
    if denominator <= 0.0:
        return 0.0
    return float(2.0 * true_positive / denominator)
