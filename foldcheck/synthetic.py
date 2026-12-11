"""确定性合成数据生成器 (仅用于验证工具链路, 不代表任何真实模型性能)。

本模块提供两个东西:

* :func:`make_synthetic_pair` —— 生成一对 ``(预测结构, 参考结构)``, 预测结构
  的 B-factor 列被写入合成的"置信度" (模拟 pLDDT);
* 若干小工具 (:func:`build_structure` / :func:`neighbor_counts` /
  :func:`synthetic_confidence`), 供 :mod:`foldcheck.report` 与
  :mod:`foldcheck.cli` 的 K 折校准复用。

之所以把生成器放在 **包内** (而不是 ``examples/`` 里), 是为了让
``python -m foldcheck demo`` 不必导入 ``examples`` 目录, 避免包与外层脚本
之间的循环依赖; ``examples/make_demo_data.py`` 只是本模块的薄封装。

**重要声明**: 这里生成的是**合成数据**, 唯一用途是让 RMSD / TM-score /
lDDT / 校准指标等全部代码路径在**零网络、零真实数据**的情况下被完整执行。
合成结构不是任何真实蛋白质, 合成"置信度"也不是任何真实模型的 pLDDT,
因此**不能**用它得出关于 AlphaFold / ESMFold 等模型性能的任何结论。
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from .pdb_io import Residue, Structure

__all__ = [
    "make_synthetic_pair",
    "build_structure",
    "neighbor_counts",
    "synthetic_confidence",
]

# 相邻 Cα-Cα 的虚拟键长 (Å)。真实蛋白质反式肽键的 Cα-Cα 距离约 3.8 Å。
_CA_BOND_LENGTH = 3.8

# sigmoid 可信度映射的中心与斜率: c = lo + (hi - lo) / (1 + exp(-(k - center) / scale))
#
# 这两个常数**必须与合成链实际的邻居数分布匹配**。最初的取值为
# center=16 / scale=4, 而实际生成出的链邻居数只有 2~15 (均值约 6), 于是
# sigmoid 落在饱和尾部, 输出几乎恒等于 0.47 —— 结果是可靠性图只剩一个分箱、
# AUROC 退化到 0.5 附近, 校准演示失去意义。现在的取值由实际分布标定
# (均值约 6.1, 标准差约 1.8), 使合成置信度覆盖约 0.54~0.97 的区间。
_CONFIDENCE_CENTER = 6.0
_CONFIDENCE_SCALE = 2.5
_CONFIDENCE_LOW = 0.45
_CONFIDENCE_HIGH = 0.98


def _random_unit_vectors(rng: np.random.Generator, count: int) -> np.ndarray:
    """球面均匀采样的单位向量 ``(count, 3)``。

    做法是取三维标准正态向量再归一化: 正态分布各向同性, 归一化后必然是
    球面上的均匀分布。这里只需要检查模长不为零 (概率上几乎不会发生),
    并不需要 Marsaglia 那种"在单位球内拒绝采样"的过程。
    """
    vectors = np.zeros((count, 3), dtype=np.float64)
    for index in range(count):
        while True:
            candidate = rng.normal(0.0, 1.0, size=3)
            norm = float(np.linalg.norm(candidate))
            # 模长过小意味着方向不可靠, 重抽一个。
            if norm > 1e-6:
                vectors[index] = candidate / norm
                break
    return vectors


def _trace_ca_chain(n_residues: int, seed: int, max_turn_deg: float = 110.0) -> np.ndarray:
    """生成一条局部刚性的 Cα 虚拟主链 ``(n_residues, 3)``。

    从原点出发, 每一步移动固定键长 :data:`_CA_BOND_LENGTH`, 方向由球面均匀
    采样得到, 但把**相邻两步方向的夹角**限制在 ``max_turn_deg`` 以内, 用来
    模拟真实主链的局部刚性。

    取值说明
    --------
    真实蛋白质中相邻 Cα-Cα 虚拟键之间的夹角约 80-150 度, 也就是说**方向的
    变化**大致在 30-100 度之间。最初的默认值 35 度过于僵硬 (那是近乎笔直的
    杆), 生成出的链邻居数几乎无变化 (标准差仅 0.3), 无法体现"核心埋藏 /
    表面暴露"的差异。默认值改为 110 度后, 链会适度蜷曲成松散球状, 邻居数
    的标准差升到约 1.8, 埋藏度梯度才显现出来。

    实现方式: 每一步把上一步的方向绕一根随机轴旋转一个角度
    (Rodrigues 公式), 再归一化。角度在 ``[20, max_turn_deg]`` 上均匀取值,
    保证链确实"走"起来而不是原地打转。
    """
    count = int(n_residues)
    if count <= 0:
        return np.zeros((0, 3), dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    coords = np.zeros((count, 3), dtype=np.float64)
    if count == 1:
        return coords

    # 起始方向任取一个单位向量。
    direction = _random_unit_vectors(rng, 1)[0]

    for index in range(1, count):
        axis = _random_unit_vectors(rng, 1)[0]
        # 随机轴与当前方向几乎共线时旋转效果很弱, 重抽一次。
        if abs(float(np.dot(axis, direction))) > 0.99:
            axis = _random_unit_vectors(rng, 1)[0]
        angle = math.radians(rng.uniform(20.0, float(max_turn_deg)))
        cos_angle = float(np.cos(angle))
        sin_angle = float(np.sin(angle))
        cross = np.cross(axis, direction)
        dot = float(np.dot(axis, direction))
        # Rodrigues 旋转公式: v' = v cosθ + (k × v) sinθ + k (k·v)(1 - cosθ)
        rotated = direction * cos_angle + cross * sin_angle + axis * dot * (1.0 - cos_angle)
        norm = float(np.linalg.norm(rotated))
        if norm < 1e-9:
            # 极端退化情况: 保持原方向, 避免除零。
            rotated = direction
            norm = float(np.linalg.norm(rotated))
        direction = rotated / norm
        coords[index] = coords[index - 1] + direction * _CA_BOND_LENGTH

    return coords


def neighbor_counts(coords: np.ndarray, cutoff: float = 8.0) -> np.ndarray:
    """每个残基在 ``cutoff`` Å 内的邻居数 (不含自身), ``(N,)`` ``int64``。

    这就是合成"可信度"的物理依据: 埋藏在结构内部的残基邻居多, 模型对它的
    预测通常更准; 暴露在表面的残基邻居少, pLDDT 通常更低。AlphaFold 的
    pLDDT 确实表现出这种"埋藏残基更可信"的分布特征。
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords 必须是 (N, 3) 的坐标矩阵, 实际为 {0}".format(coords.shape))
    count = int(coords.shape[0])
    if count == 0:
        return np.zeros((0,), dtype=np.int64)
    squared_norms = np.sum(coords * coords, axis=1)
    gram = squared_norms[:, None] + squared_norms[None, :] - 2.0 * (coords @ coords.T)
    np.maximum(gram, 0.0, out=gram)
    distances = np.sqrt(gram)
    mask = (distances < float(cutoff)) & (~np.eye(count, dtype=bool))
    return mask.sum(axis=1).astype(np.int64)


def synthetic_confidence(counts: np.ndarray) -> np.ndarray:
    """把邻居数映射成合成的"真实可信度" ``c_i in [0.45, 0.98]``。

    用 sigmoid 映射 ``c = lo + (hi - lo) / (1 + exp(-(k - center) / scale))``:
    邻居越多 (越埋藏) 的残基越可信。当所有残基的邻居数完全相同时 (例如
    单残基结构或所有坐标重合), 映射退化, 此时统一取 0.70。

    Parameters
    ----------
    counts:
        每个残基的邻居数 ``(N,)``。

    Returns
    -------
    numpy.ndarray
        ``(N,)`` ``float64``, 取值在 ``[0.45, 0.98]``。
    """
    count_array = np.asarray(counts, dtype=np.float64).reshape(-1)
    if count_array.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    if float(np.max(count_array) - np.min(count_array)) < 1e-12:
        return np.full(count_array.shape[0], 0.70, dtype=np.float64)
    exponent = -(count_array - _CONFIDENCE_CENTER) / _CONFIDENCE_SCALE
    mapped = _CONFIDENCE_LOW + (_CONFIDENCE_HIGH - _CONFIDENCE_LOW) / (1.0 + np.exp(exponent))
    return np.clip(mapped, _CONFIDENCE_LOW, _CONFIDENCE_HIGH)


def build_structure(
    coords: np.ndarray,
    plddt: np.ndarray,
    chain: str = "A",
    resname: str = "GLY",
    start: int = 1,
    source: str = "",
) -> Structure:
    """把 Cα 坐标矩阵与 pLDDT 数组组装成一个 CA-only 的 :class:`Structure`。

    Parameters
    ----------
    coords:
        ``(N, 3)`` Cα 坐标。
    plddt:
        ``(N,)`` pLDDT (0-100); 会被写进 ``CA`` 原子的 B-factor, 与真实模型
        输出 PDB 的做法一致。
    chain:
        链 ID。
    resname:
        三字母残基名 (合成数据没有真实序列, 统一用 ``GLY``)。
    start:
        起始残基序号 (默认 1)。
    source:
        :attr:`Structure.source` 字段。

    Returns
    -------
    Structure
        含 ``N`` 个残基, 每个残基只有一个 ``CA`` 原子。
    """
    coord_array = np.asarray(coords, dtype=np.float64)
    if coord_array.ndim != 2 or coord_array.shape[1] != 3:
        raise ValueError(
            "coords 必须是 (N, 3) 的坐标矩阵, 实际为 {0}".format(coord_array.shape)
        )
    plddt_array = np.asarray(plddt, dtype=np.float64).reshape(-1)
    if plddt_array.shape[0] != coord_array.shape[0]:
        raise ValueError(
            "plddt 与 coords 长度必须一致, 实际为 {0} 与 {1}".format(
                plddt_array.shape[0], coord_array.shape[0]
            )
        )

    residues: List[Residue] = []
    for index in range(int(coord_array.shape[0])):
        residue = Residue(
            chain=chain,
            resseq=int(start) + index,
            icode=" ",
            resname=resname,
        )
        residue.atoms["CA"] = np.asarray(coord_array[index], dtype=np.float64).reshape(3)
        residue.bfactor["CA"] = float(plddt_array[index])
        residues.append(residue)
    return Structure(residues=residues, source=source)


def make_synthetic_pair(
    n_residues: int = 120,
    seed: int = 0,
    noise_scale: float = 1.6,
) -> Tuple[Structure, Structure]:
    """生成一对合成的 ``(预测结构, 参考结构)``。

    **这是合成数据, 仅用于验证工具链路, 不代表任何真实模型性能。**
    生成过程是确定性的: 同一个 ``(n_residues, seed, noise_scale)`` 永远
    得到完全相同的两个结构, 因此可以用作回归测试与文档示例的固定输入。

    生成步骤
    --------
    1. **参考主链**: 用 ``numpy.random.default_rng(seed)`` 生成一条 CA-only
       虚拟主链。从原点出发, 每步长 3.8 Å, 方向球面均匀采样, 但相邻方向的
       夹角限制在 20-35 度之间 (模拟真实主链的局部刚性)。
    2. **真实可信度** ``c_i in [0.45, 0.98]``: 由该残基 8 Å 内的邻居数经
       sigmoid 映射得到, 邻居越多 (越埋藏) 越可信, 模拟真实 pLDDT 的分布
       特征。
    3. **预测结构**: 在参考坐标上加各向同性高斯噪声, 每个残基的噪声标准差
       ``sigma_i = noise_scale * (1.0 - c_i) + 0.2`` (Å), 于是噪声大小与
       可信度负相关。
    4. **合成 pLDDT**: 把 ``c_i * 100`` 写进预测结构的 B-factor 列。

    因为步骤 3 与步骤 4 用的是同一个 ``c_i`` 但一个是"真实偏差"、一个是
    "模型自报置信度", 两者之间**不存在精确的函数关系** (噪声是随机的,
    且每残基只有一个观测), 因此合成数据一定会表现出过度自信或欠自信的
    校准偏差, 温度标定与等渗回归能产生可见的变化。

    Parameters
    ----------
    n_residues:
        残基数; 必须 ``>= 1``。小值 (如 8) 与默认值都必须能正常运行。
    seed:
        随机种子, 保证可复现。
    noise_scale:
        噪声尺度 (Å); 越大预测越差。

    Returns
    -------
    (prediction, reference)
        两个 :class:`Structure`, 残基编号都是 ``1..n_residues``、链 ID 都是
        ``"A"``, 含 CA 的残基一一对应。``prediction`` 的 B-factor 是合成
        pLDDT, ``reference`` 的 B-factor 统一为 0。
    """
    count = int(n_residues)
    if count <= 0:
        raise ValueError("n_residues 必须为正整数, 实际为 {0}".format(n_residues))
    if float(noise_scale) < 0.0:
        raise ValueError("noise_scale 必须非负, 实际为 {0}".format(noise_scale))

    reference_coords = _trace_ca_chain(count, seed=int(seed))
    counts = neighbor_counts(reference_coords, cutoff=8.0)
    confidence = synthetic_confidence(counts)

    rng = np.random.default_rng(int(seed) + 1)
    sigma = float(noise_scale) * (1.0 - confidence) + 0.2
    noise = rng.normal(0.0, 1.0, size=reference_coords.shape) * sigma[:, None]
    prediction_coords = reference_coords + noise

    reference = build_structure(
        reference_coords,
        np.zeros((count,), dtype=np.float64),
        source="synthetic_reference",
    )
    prediction = build_structure(
        prediction_coords,
        confidence * 100.0,
        source="synthetic_prediction",
    )
    return prediction, reference
