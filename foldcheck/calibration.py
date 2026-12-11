"""置信度校准: 可靠性图 / ECE / MCE / Brier / NLL / AUROC / AP / AURC, 以及后处理.

分析设定
--------
把结构预测模型输出的 `pLDDT` (值域 0-100) 除以 100 当作模型对"该残基预测
正确"的**置信度** ``conf``, 把"该残基的预测偏差小于阈值"当作**真实标签**
``correct`` (由 :mod:`foldcheck.metrics` 的 :func:`per_residue_error` 与
:func:`binarize_by_error` 得到)。于是一个结构预测问题就变成了一个逐残基的
二分类校准问题: 我们想知道"模型说 0.9 可信的地方, 实际真的正确了 90% 吗?"

**理想校准 (perfect calibration)** 的定义是::

    P(correct = 1 | conf = p) = p     for all p in [0, 1]

所有指标都在衡量实际数据偏离这个等式的程度。注意: 一个模型可以**非常不准
但校准得很好** (所有残基都错, 且 conf 都很低), 也可以**很准但校准很差**
(残基几乎都对, 但 conf 只有 0.6)。校准指标衡量的是后者 (置信度是否可信),
不衡量前者 (模型是否准确), 两者必须一起看。

所有函数均为纯 ``numpy`` 实现, 不依赖 scikit-learn / SciPy。
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

__all__ = [
    "binarize_by_error",
    "reliability_curve",
    "expected_calibration_error",
    "maximum_calibration_error",
    "brier_score",
    "negative_log_likelihood",
    "auroc",
    "average_precision",
    "risk_coverage_curve",
    "aurc",
    "sigmoid",
    "prob_to_logit",
    "TemperatureScaler",
    "IsotonicCalibrator",
]


def _as_1d(values, name: str) -> np.ndarray:
    """把输入规整成 ``(N,)`` 的 ``float64`` 一维数组。"""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.ndim != 1:
        raise ValueError("{0} 必须是一维数组".format(name))
    return array


def _validate_conf_correct(conf, correct) -> Tuple[np.ndarray, np.ndarray]:
    """校验置信度与标签长度一致, 并返回规整后的数组。"""
    conf_array = _as_1d(conf, "conf")
    correct_array = _as_1d(correct, "correct")
    if conf_array.shape[0] != correct_array.shape[0]:
        raise ValueError(
            "conf 与 correct 长度必须一致, 实际为 {0} 与 {1}".format(
                conf_array.shape[0], correct_array.shape[0]
            )
        )
    return conf_array, correct_array


def sigmoid(x) -> np.ndarray:
    """数值稳定的 sigmoid。

    对 ``x >= 0`` 用 ``1 / (1 + exp(-x))``, 对 ``x < 0`` 用
    ``exp(x) / (1 + exp(x))``, 避免 ``exp`` 在大负数上溢出。
    """
    array = np.asarray(x, dtype=np.float64)
    out = np.empty_like(array)
    positive = array >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-array[positive]))
    exp_x = np.exp(array[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def binarize_by_error(errors: np.ndarray, threshold: float = 2.0) -> np.ndarray:
    """按偏差阈值把每个残基二值化为"预测是否正确"。

    Parameters
    ----------
    errors:
        每个残基的偏差 (Å), 通常来自
        :func:`foldcheck.metrics.per_residue_error`。
    threshold:
        判定阈值 (Å), 默认 2.0。**严格小于**阈值记为正确。

    Returns
    -------
    numpy.ndarray
        ``(N,)`` 的 ``int64`` 数组, 取值为 0 (错误) 或 1 (正确)。

    Notes
    -----
    这个 2 Å 阈值只是工程上的常用近似 (与 CAMEO / AlphaFold 的
    "correct residue" 定义同量级), 不是任何官方标准; 可通过
    ``--threshold`` 调整。阈值本身不改变校准指标的定义, 只改变标签。
    """
    error_array = _as_1d(errors, "errors")
    if error_array.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    return (error_array < float(threshold)).astype(np.int64)


def reliability_curve(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> List[Dict[str, float]]:
    """可靠性图 (reliability diagram) 的分箱统计。

    在 ``[0, 1]`` 上做**等宽**分箱, 第 ``b`` 个箱子覆盖
    ``[b / n_bins, (b + 1) / n_bins]`` (最后一个箱子右端闭合, 保证
    ``conf == 1.0`` 不会被丢掉)。

    Parameters
    ----------
    conf:
        置信度 ``(N,)``, 取值应在 ``[0, 1]``。
    correct:
        0/1 标签 ``(N,)``。
    n_bins:
        分箱数, 默认 10。

    Returns
    -------
    list of dict
        每个**非空**箱子一个元素, 键为 ``bin_lo`` / ``bin_hi`` / ``count``
        / ``mean_conf`` / ``accuracy``。空箱子会被直接跳过 (不产生除零,
        也不会出现 ``nan``)。输入全空时返回空列表。

    Notes
    -----
    理想校准下每个箱子的 ``accuracy`` 应等于 ``mean_conf``, 即点应落在
    ``y = x`` 上。``accuracy > mean_conf`` 表示**欠自信** (underc confident),
    ``accuracy < mean_conf`` 表示**过度自信** (overconfident)。
    """
    conf_array, correct_array = _validate_conf_correct(conf, correct)
    bins = int(n_bins)
    if bins <= 0:
        raise ValueError("n_bins 必须为正整数, 实际为 {0}".format(n_bins))
    total = conf_array.shape[0]
    if total == 0:
        return []

    clipped = np.clip(conf_array, 0.0, 1.0)
    # floor(p * bins) 天然处理了等宽分箱; conf == 1.0 会落到 bins, 夹回最后一箱。
    bin_index = np.floor(clipped * bins).astype(np.int64)
    bin_index = np.clip(bin_index, 0, bins - 1)

    curve: List[Dict[str, float]] = []
    for b in range(bins):
        mask = bin_index == b
        count = int(np.count_nonzero(mask))
        if count == 0:
            # 空箱: 跳过, 避免 0/0 产生 nan。
            continue
        curve.append(
            {
                "bin_lo": float(b) / float(bins),
                "bin_hi": float(b + 1) / float(bins),
                "count": float(count),
                "mean_conf": float(np.mean(clipped[mask])),
                "accuracy": float(np.mean(correct_array[mask])),
            }
        )
    return curve


def expected_calibration_error(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> float:
    """期望校准误差 ECE = ``sum_b (n_b / N) * |acc_b - conf_b|``。

    用 :func:`reliability_curve` 的分箱结果加权求和; 空箱不计入 (分子分母
    都不贡献)。输入为空时返回 ``float('nan')`` (没有样本时 ECE 无定义)。
    """
    conf_array, correct_array = _validate_conf_correct(conf, correct)
    total = conf_array.shape[0]
    if total == 0:
        return float("nan")
    curve = reliability_curve(conf_array, correct_array, n_bins=n_bins)
    if not curve:
        return float("nan")
    value = 0.0
    for entry in curve:
        weight = entry["count"] / float(total)
        value += weight * abs(entry["accuracy"] - entry["mean_conf"])
    return float(value)


def maximum_calibration_error(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> float:
    """最大校准误差 MCE = ``max_b |acc_b - conf_b|`` (空箱不计入)。

    输入为空或所有箱子为空时返回 ``float('nan')``。
    """
    conf_array, correct_array = _validate_conf_correct(conf, correct)
    if conf_array.shape[0] == 0:
        return float("nan")
    curve = reliability_curve(conf_array, correct_array, n_bins=n_bins)
    if not curve:
        return float("nan")
    return float(max(abs(entry["accuracy"] - entry["mean_conf"]) for entry in curve))


def brier_score(conf: np.ndarray, correct: np.ndarray) -> float:
    """Brier score = ``mean((conf - correct)^2)``, 越小越好; 空输入返回 nan。"""
    conf_array, correct_array = _validate_conf_correct(conf, correct)
    if conf_array.shape[0] == 0:
        return float("nan")
    diff = conf_array - correct_array
    return float(np.mean(diff * diff))


def negative_log_likelihood(conf: np.ndarray, correct: np.ndarray) -> float:
    """负对数似然 NLL = ``-mean(y * log(p) + (1 - y) * log(1 - p))``。

    ``conf`` 会被夹到 ``[1e-12, 1 - 1e-12]`` 以避免 ``log(0)``; 空输入返回 nan。
    """
    conf_array, correct_array = _validate_conf_correct(conf, correct)
    if conf_array.shape[0] == 0:
        return float("nan")
    epsilon = 1e-12
    clipped = np.clip(conf_array, epsilon, 1.0 - epsilon)
    terms = correct_array * np.log(clipped) + (1.0 - correct_array) * np.log(1.0 - clipped)
    return float(-np.mean(terms))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC: 用 Mann-Whitney U 秩和公式实现, 并列分数用平均秩。

    Parameters
    ----------
    scores:
        连续打分 ``(N,)`` (分数越高越倾向为正类), 这里就是置信度。
    labels:
        0/1 标签 ``(N,)``。

    Returns
    -------
    float
        AUROC, 范围 0-1。定义上等于"随机取一个正样本与一个负样本, 正样本
        分数更高的概率" (并列按 0.5 计)。

    Notes
    -----
    * 公式: ``AUROC = (U1 / (n_pos * n_neg))``, 其中
      ``U1 = R_pos - n_pos * (n_pos + 1) / 2``, ``R_pos`` 是正样本的秩和。
    * **标签只有一类时** (``n_pos == 0`` 或 ``n_neg == 0``), AUROC 没有
      定义, 本函数约定返回 ``0.5`` (等价于"与随机猜测无异"), 调用方应
      结合样本量自行判断该值是否可用。
    * 分数全为常数时所有秩都并列, ``U1 / (n_pos * n_neg)`` 恰好得 0.5。
    * 空输入返回 ``float('nan')``。
    """
    score_array = _as_1d(scores, "scores")
    label_array = _as_1d(labels, "labels")
    if score_array.shape[0] != label_array.shape[0]:
        raise ValueError(
            "scores 与 labels 长度必须一致, 实际为 {0} 与 {1}".format(
                score_array.shape[0], label_array.shape[0]
            )
        )
    total = score_array.shape[0]
    if total == 0:
        return float("nan")
    positive = label_array > 0.5
    n_pos = int(np.count_nonzero(positive))
    n_neg = int(total - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    ranks = _average_ranks(score_array)
    rank_sum_pos = float(np.sum(ranks[positive]))
    u1 = rank_sum_pos - float(n_pos) * float(n_pos + 1) / 2.0
    return float(u1 / (float(n_pos) * float(n_neg)))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """返回 ``values`` 的 1-based 平均秩 (并列值共享平均秩)。

    用"排序 + 分组边界"实现, 复杂度 ``O(N log N)``, 不依赖 scipy。
    """
    n = values.shape[0]
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    # 找出每个"值相同的连续区间"的起止位置。
    boundaries = np.flatnonzero(np.diff(sorted_values) != 0.0) + 1
    starts = np.concatenate((np.asarray([0], dtype=np.int64), boundaries))
    ends = np.concatenate((boundaries, np.asarray([n], dtype=np.int64)))
    for start, end in zip(starts.tolist(), ends.tolist()):
        # 1-based 平均秩: (start+1 + end) / 2
        average = (float(start + 1) + float(end)) / 2.0
        ranks_sorted[start:end] = average
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """平均精度 AP: PR 曲线下面积 (阶梯法, 按分数降序累加 precision * Δrecall)。

    Parameters
    ----------
    scores, labels:
        打分与 0/1 标签 ``(N,)``。

    Returns
    -------
    float
        AP, 范围 0-1。没有任何正样本时返回 ``0.0`` (约定); 空输入返回 nan。

    Notes
    -----
    实现方式: 按分数降序排序, 逐个样本累加, 每当遇到一个正样本就结算一次
    ``precision * (1 / n_pos)``。这等价于对 PR 曲线做左端点阶梯积分
    (与 scikit-learn 的 ``average_precision_score`` 定义一致)。并列分数会
    被当作一个整体依次处理, 因此结果可能略依赖排序的稳定性。
    """
    score_array = _as_1d(scores, "scores")
    label_array = _as_1d(labels, "labels")
    if score_array.shape[0] != label_array.shape[0]:
        raise ValueError(
            "scores 与 labels 长度必须一致, 实际为 {0} 与 {1}".format(
                score_array.shape[0], label_array.shape[0]
            )
        )
    total = score_array.shape[0]
    if total == 0:
        return float("nan")
    positive = (label_array > 0.5).astype(np.float64)
    n_pos = float(np.sum(positive))
    if n_pos <= 0.0:
        return 0.0

    order = np.argsort(-score_array, kind="mergesort")
    sorted_labels = positive[order]
    cumulative_positives = np.cumsum(sorted_labels)
    ranks = np.arange(1, total + 1, dtype=np.float64)
    precision_at = cumulative_positives / ranks
    return float(np.sum(precision_at * sorted_labels) / n_pos)


def risk_coverage_curve(conf: np.ndarray, correct: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """选择性预测的 risk-coverage 曲线。

    按置信度**降序**排序, 依次保留前 ``k`` 个残基 (``k = 1..N``), 返回:

    * ``coverages[k-1] = k / N``: 覆盖率 (保留了多少比例的残基);
    * ``risks[k-1] = 1 - mean(correct[:k])``: 风险 (保留部分里的错误率)。

    Parameters
    ----------
    conf, correct:
        置信度与 0/1 标签 ``(N,)``。

    Returns
    -------
    (coverages, risks)
        两个 ``(N,)`` ``float64`` 数组。空输入返回两个空数组。

    Notes
    -----
    AURC 是这条曲线的下面积; 校准好的模型在低覆盖率区域风险应该很低。
    """
    conf_array, correct_array = _validate_conf_correct(conf, correct)
    total = conf_array.shape[0]
    if total == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    # 降序 + mergesort 保证并列置信度的处理是确定性的。
    order = np.argsort(-conf_array, kind="mergesort")
    sorted_labels = correct_array[order]
    cumulative = np.cumsum(sorted_labels)
    counts = np.arange(1, total + 1, dtype=np.float64)
    coverages = counts / float(total)
    risks = 1.0 - cumulative / counts
    return coverages, risks


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """AURC: risk-coverage 曲线下面积 (梯形积分), 越小越好。

    这里的 AURC 是**未归一化**的面积, 取值范围 ``[0, 1]``: 曲线从
    ``(1/N, risk_1)`` 走到 ``(1, risk_all)``, 用 ``np.trapz`` 在覆盖率轴上
    积分。空输入返回 ``float('nan')``。

    Notes
    -----
    未归一化面积的下界不是 0 (曲线左端有 ``1/N`` 的偏移), 因此不同长度的
    结构之间不应对 AURC 的绝对值做严格横向比较; 需要横向比较时可以自行除以
    ``(1 - 1/N)`` 归一化 (本工具为保持定义直白, 不做归一化)。
    """
    conf_array, correct_array = _validate_conf_correct(conf, correct)
    if conf_array.shape[0] == 0:
        return float("nan")
    coverages, risks = risk_coverage_curve(conf_array, correct_array)
    if coverages.shape[0] == 1:
        # 只有一个点, 面积按 0 处理 (np.trapz 对单点返回 0.0)。
        return 0.0
    return float(np.trapz(risks, coverages))


def prob_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """把概率 (如 pLDDT / 100) 转成 logit, 供 :class:`TemperatureScaler` 使用。

    Parameters
    ----------
    p:
        概率 ``(N,)``。会先被夹到 ``[eps, 1 - eps]``, 避免 ``log(0)``。
    eps:
        夹取边界, 默认 ``1e-6`` (对应 logit 约 ``±13.8``)。

    Returns
    -------
    numpy.ndarray
        ``log(p / (1 - p))``。
    """
    probability = np.clip(_as_1d(p, "p"), float(eps), 1.0 - float(eps))
    return np.log(probability / (1.0 - probability))


class TemperatureScaler:
    """单参数温度标定 (Guo et al. 2017), 针对二分类 BCE 损失。

    模型: ``p_calibrated = sigmoid(logit / T)``, 其中 ``T > 0`` 是可学习参数。

    * ``T > 1`` 会把概率往 0.5 拉 (缓解**过度自信**);
    * ``T < 1`` 会把概率推离 0.5 (缓解**欠自信**)。

    用法::

        scaler = TemperatureScaler().fit(prob_to_logit(plddt / 100.0), correct)
        calibrated = scaler.transform(prob_to_logit(plddt / 100.0))

    拟合用**纯 numpy 的一维黄金分割搜索**在 ``log T`` 空间进行, 搜索区间
    ``[-3, 3]`` (即 ``T in [0.0498, 20.09]``), 不依赖 scipy。
    """

    def __init__(self) -> None:
        self.temperature_: float = 1.0
        self.log_temperature_: float = 0.0

    def _bce(self, logits: np.ndarray, labels: np.ndarray, log_temperature: float) -> float:
        """给定 log T 时的平均二元交叉熵。"""
        temperature = math.exp(log_temperature)
        probabilities = sigmoid(logits / temperature)
        epsilon = 1e-12
        clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
        terms = labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped)
        return float(-np.mean(terms))

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        """在验证集上拟合温度 T (最小化二分类 BCE)。

        Parameters
        ----------
        logits:
            实数打分 ``(N,)``; pLDDT 这类概率要先经 :func:`prob_to_logit` 转换。
        labels:
            0/1 标签 ``(N,)``。

        Returns
        -------
        TemperatureScaler
            ``self`` (就地拟合, 同时支持链式调用)。

        Notes
        -----
        * 搜索在 ``log T in [-3, 3]`` 上做标准黄金分割搜索, 迭代上限 200 次,
          并在区间宽度小于 ``1e-10`` 时提前收敛 (黄金分割每轮把区间缩到
          ``0.618`` 倍, 200 次远多于双精度所需, 提前退出只是省算力)。
        * 输入为空、或标签只有一类时, BCE 与 T 无关 (退化情形), 此时直接
          保持 ``T = 1.0``, 不做无意义的搜索。
        """
        logit_array = _as_1d(logits, "logits")
        label_array = _as_1d(labels, "labels")
        if logit_array.shape[0] != label_array.shape[0]:
            raise ValueError(
                "logits 与 labels 长度必须一致, 实际为 {0} 与 {1}".format(
                    logit_array.shape[0], label_array.shape[0]
                )
            )
        self.temperature_ = 1.0
        self.log_temperature_ = 0.0
        if logit_array.shape[0] == 0:
            return self
        positive = label_array > 0.5
        n_pos = int(np.count_nonzero(positive))
        if n_pos == 0 or n_pos == logit_array.shape[0]:
            # 标签只有一类: BCE 的下界由 T -> 极端值决定, 不存在唯一最优 T。
            return self

        low = -3.0
        high = 3.0
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # 1 / phi ~ 0.6180339887
        c = high - inv_phi * (high - low)
        d = low + inv_phi * (high - low)
        f_c = self._bce(logit_array, label_array, c)
        f_d = self._bce(logit_array, label_array, d)
        for _ in range(200):
            if abs(high - low) < 1e-10:
                break
            if f_c < f_d:
                high = d
                d = c
                f_d = f_c
                c = high - inv_phi * (high - low)
                f_c = self._bce(logit_array, label_array, c)
            else:
                low = c
                c = d
                f_c = f_d
                d = low + inv_phi * (high - low)
                f_d = self._bce(logit_array, label_array, d)

        best_log_temperature = 0.5 * (low + high)
        self.log_temperature_ = float(best_log_temperature)
        self.temperature_ = float(math.exp(best_log_temperature))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """返回标定后的概率 ``sigmoid(logits / T)``。

        未调用 :meth:`fit` 时 ``T = 1.0``, 因此 ``transform`` 是恒等映射
        (对 logit 而言), 不会静默产生错误结果。
        """
        logit_array = _as_1d(logits, "logits")
        if logit_array.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        return sigmoid(logit_array / self.temperature_)


class IsotonicCalibrator:
    """等渗回归 (isotonic regression) 校准器, 用 PAVA 拟合单调映射。

    目标: 找一个**单调不减**的函数 ``g: [0,1] -> [0,1]``, 使
    ``mean((g(conf) - y)^2)`` 最小。单调性是校准场景下的合理先验: 置信度
    更高的残基不应该有更低的正确率。

    算法 (PAVA, Pool Adjacent Violators Algorithm):

    1. 按 ``conf`` 升序排序; 相同 ``conf`` 的样本先聚合成一个块, 块的值是
       这些样本标签的加权平均;
    2. 从左到右扫描, 只要当前块的值 < 前一个块的值, 就把两块合并 (池化),
       合并后的值是两个块标签的加权平均;
    3. 重复直到所有相邻块满足 "左 <= 右"; 得到的块序列就是一个单调不减的
       阶梯函数。

    本实现是**加权**版本 (权重 = 每个置信度取值的样本数), 在纯 Python 列表
    上做合并, 复杂度 ``O(K log K)`` (``K`` 为不同置信度取值的个数, 排序主导)。
    """

    def __init__(self) -> None:
        self.x_: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.y_: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.n_features_: int = 0

    def fit(self, conf: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        """用 PAVA 拟合 ``conf -> P(correct)`` 的单调映射。

        Parameters
        ----------
        conf:
            置信度 ``(N,)``, 取值应在 ``[0, 1]``。
        labels:
            0/1 标签 ``(N,)``。

        Returns
        -------
        IsotonicCalibrator
            ``self`` (就地拟合)。

        Notes
        -----
        * 输入为空时, 拟合结果为空映射; :meth:`transform` 会退化为恒等映射
          (返回输入本身), 不会抛异常。
        * 相同 ``conf`` 的样本在排序后是连续的一段, 会被聚合成一个块再参与
          PAVA, 因此输出严格保持了"相同输入 -> 相同输出"。
        * 只有严格递减 (``current < previous``) 才触发合并, 于是 PAVA 的
          输出保证**单调不减**, 且不会把本来就相等的相邻块合并掉。
        """
        conf_array = np.clip(_as_1d(conf, "conf"), 0.0, 1.0)
        label_array = _as_1d(labels, "labels")
        if conf_array.shape[0] != label_array.shape[0]:
            raise ValueError(
                "conf 与 labels 长度必须一致, 实际为 {0} 与 {1}".format(
                    conf_array.shape[0], label_array.shape[0]
                )
            )
        self.n_features_ = int(conf_array.shape[0])
        if conf_array.shape[0] == 0:
            self.x_ = np.zeros((0,), dtype=np.float64)
            self.y_ = np.zeros((0,), dtype=np.float64)
            return self

        order = np.argsort(conf_array, kind="mergesort")
        sorted_conf = conf_array[order]
        sorted_labels = label_array[order]

        # 1) 把相同 conf 聚合成 (x, 加权均值, 权重) 块。
        unique_x: List[float] = []
        block_value: List[float] = []
        block_weight: List[float] = []
        boundaries = np.flatnonzero(np.diff(sorted_conf) != 0.0) + 1
        starts = np.concatenate((np.asarray([0], dtype=np.int64), boundaries))
        ends = np.concatenate((boundaries, np.asarray([sorted_conf.shape[0]], dtype=np.int64)))
        for start, end in zip(starts.tolist(), ends.tolist()):
            weight = float(end - start)
            value = float(np.sum(sorted_labels[start:end]) / weight)
            unique_x.append(float(sorted_conf[start]))
            block_value.append(value)
            block_weight.append(weight)

        # 2) PAVA: 只在"当前块均值 < 前一个块均值"时合并 (违序池化)。
        #    merged_value[k] 覆盖 unique_x 中从 merged_start[k] 到
        #    merged_start[k+1] (最后一块到结尾) 的所有取值。
        merged_value: List[float] = []
        merged_weight: List[float] = []
        merged_start: List[int] = []
        for idx in range(len(unique_x)):
            merged_value.append(block_value[idx])
            merged_weight.append(block_weight[idx])
            merged_start.append(idx)
            while len(merged_value) >= 2 and merged_value[-2] > merged_value[-1]:
                # 右侧块并入左侧块: 均值按权重加权, 起始下标保留左侧的。
                value_right = merged_value.pop()
                weight_right = merged_weight.pop()
                merged_start.pop()
                value_left = merged_value.pop()
                weight_left = merged_weight.pop()
                start_left = merged_start.pop()
                total_weight = weight_left + weight_right
                merged_value.append(
                    (value_left * weight_left + value_right * weight_right) / total_weight
                )
                merged_weight.append(total_weight)
                merged_start.append(start_left)

        # 3) 展开成台阶函数: 每个块内的所有 x 共享同一个 y。
        step_x: List[float] = []
        step_y: List[float] = []
        block_count = len(merged_value)
        for block_position in range(block_count):
            start_index = merged_start[block_position]
            if block_position + 1 < block_count:
                end_index = merged_start[block_position + 1]
            else:
                end_index = len(unique_x)
            for index in range(start_index, end_index):
                step_x.append(unique_x[index])
                step_y.append(merged_value[block_position])

        self.x_ = np.asarray(step_x, dtype=np.float64)
        self.y_ = np.asarray(step_y, dtype=np.float64)
        return self

    def transform(self, conf: np.ndarray) -> np.ndarray:
        """用 ``np.interp`` 在拟合出的单调阶梯上插值。

        Parameters
        ----------
        conf:
            待校准的置信度 ``(N,)``。

        Returns
        -------
        numpy.ndarray
            标定后的概率 ``(N,)``, 与拟合结果一样单调不减。

        Notes
        -----
        ``np.interp`` 在查询点**落在拟合区间之外**时返回端点值
        (即 ``conf < x_[0]`` 返回 ``y_[0]``, ``conf > x_[-1]`` 返回
        ``y_[-1]``), 这正是校准场景想要的钳位行为。未拟合 (空映射) 时直接
        返回输入本身。
        """
        conf_array = np.clip(_as_1d(conf, "conf"), 0.0, 1.0)
        if conf_array.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        if self.x_.shape[0] == 0:
            return conf_array.copy()
        return np.interp(conf_array, self.x_, self.y_)
