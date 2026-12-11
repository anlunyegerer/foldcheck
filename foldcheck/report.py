"""端到端评估与校准流程, 以及文本报告 / JSON / 可靠性图输出。

本模块把 :mod:`foldcheck.pdb_io` (读结构)、:mod:`foldcheck.metrics`
(结构相似性) 与 :mod:`foldcheck.calibration` (置信度校准) 串成两条流水线:

* :func:`evaluate_pair` —— 结构相似性 + 原始置信度的校准指标;
* :func:`calibrate_pair` —— 在 :func:`evaluate_pair` 基础上, 用 **K 折样本外**
  评估温度标定与等渗回归的效果。

关于 K 折 (重要)
----------------
温度标定与等渗回归都是**有参数的映射**, 如果在同一批残基上既拟合参数又评估
误差, 评估结果会被系统性高估 (等渗回归尤其严重: 它是分段常数函数, 拟合得
足够细时可以把训练集上的误差压到接近 0)。因此 :func:`calibrate_pair` 强制
用 K 折交叉验证: 把残基**按顺序**切成 ``n_folds`` 段 (不 shuffle, 保证完全
确定性), 轮流留出一段作为验证集, 只用其余段拟合, 最后把所有留出段的预测
拼起来, 在**完整样本**上计算 ECE / Brier / NLL。这样得到的才是"面对新残基
时"的校准误差, 与原始 (未标定) 的 ``ece_raw`` 可直接比较。

刻意**不** shuffle 的原因: 残基在序列上相邻, 误差高度相关; 随机切分会让
相邻残基同时出现在训练与验证集里, 造成信息泄漏。按顺序切段至少保证验证段
与训练段在序列上是分开的。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .calibration import (
    IsotonicCalibrator,
    TemperatureScaler,
    auroc,
    aurc,
    average_precision,
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
    negative_log_likelihood,
    prob_to_logit,
    reliability_curve,
)
from .metrics import (
    contact_map_f1,
    gdt_ha,
    gdt_ts,
    lddt,
    per_residue_error,
    rmsd,
    tm_score,
)
from .pdb_io import Structure, align_residues

__all__ = [
    "evaluate_pair",
    "calibrate_pair",
    "format_report",
    "save_json",
    "load_json",
    "plot_reliability",
]

# 残基数低于该值时, "校准" 与 "相似性" 指标都不可靠 (只有 1-2 个残基时
# lDDT 没有任何残基对, TM-score 的 d0 也会退化), 统一记为 None 并说明原因。
_MIN_RESIDUES_FOR_METRICS = 3


def _finite_or_none(value: Any) -> Optional[float]:
    """把 numpy 标量转成 Python float; ``nan`` / ``inf`` 统一转成 ``None``。

    这一步是 :func:`save_json` 能正常工作的前提: 标准 ``json`` 模块默认会把
    ``NaN`` / ``Infinity`` 写成非标准 JSON 字面量, 很多解析器会拒绝。
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _safe(compute: Callable[[], Any]) -> Tuple[Any, Optional[str]]:
    """执行一个指标计算, 捕获异常并返回 ``(值, 错误信息)``。"""
    try:
        return compute(), None
    except Exception as error:  # noqa: BLE001 - 报告层要尽量容错, 不因单个指标崩溃
        return None, "{0}: {1}".format(type(error).__name__, error)


def _calibration_metrics(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int,
) -> Dict[str, Any]:
    """一组置信度二分类指标的公共实现。

    Parameters
    ----------
    conf:
        置信度 ``(N,)``, 取值 ``[0, 1]``。
    correct:
        0/1 标签 ``(N,)``。
    n_bins:
        ECE / MCE / 可靠性图的分箱数。

    Returns
    -------
    dict
        含 ``ece`` / ``mce`` / ``brier`` / ``nll`` / ``auroc`` /
        ``average_precision`` / ``aurc`` / ``reliability`` 的字典,
        所有浮点都已转成 Python ``float`` (不可计算的为 ``None``)。
    """
    curve = reliability_curve(conf, correct, n_bins=n_bins)
    reliability: List[Dict[str, Any]] = []
    for entry in curve:
        reliability.append(
            {
                "bin_lo": float(entry["bin_lo"]),
                "bin_hi": float(entry["bin_hi"]),
                "count": int(entry["count"]),
                "mean_conf": _finite_or_none(entry["mean_conf"]),
                "accuracy": _finite_or_none(entry["accuracy"]),
            }
        )
    return {
        "ece": _finite_or_none(expected_calibration_error(conf, correct, n_bins=n_bins)),
        "mce": _finite_or_none(maximum_calibration_error(conf, correct, n_bins=n_bins)),
        "brier": _finite_or_none(brier_score(conf, correct)),
        "nll": _finite_or_none(negative_log_likelihood(conf, correct)),
        "auroc": _finite_or_none(auroc(conf, correct)),
        "average_precision": _finite_or_none(average_precision(conf, correct)),
        "aurc": _finite_or_none(aurc(conf, correct)),
        "reliability": reliability,
    }


def _empty_result(
    n_residues: int,
    error_threshold: float,
    n_bins: int,
    reason: str,
) -> Dict[str, Any]:
    """残基数不足时的占位结果: 所有指标为 ``None``, 并给出原因。"""
    return {
        "n_residues": int(n_residues),
        "rmsd": None,
        "tm_score": None,
        "gdt_ts": None,
        "gdt_ha": None,
        "lddt": None,
        "contact_f1": None,
        "error_threshold": float(error_threshold),
        "error_mean": None,
        "error_median": None,
        "plddt_mean": None,
        "ece": None,
        "mce": None,
        "brier": None,
        "nll": None,
        "auroc": None,
        "average_precision": None,
        "aurc": None,
        "reliability": [],
        "n_bins": int(n_bins),
        "reason": reason,
    }


def evaluate_pair(
    pred: Structure,
    ref: Structure,
    chain_pred: Optional[str] = None,
    chain_ref: Optional[str] = None,
    error_threshold: float = 2.0,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """评估一对 (预测, 参考) 结构, 返回可 JSON 序列化的指标字典。

    Parameters
    ----------
    pred, ref:
        预测结构与参考 (实验) 结构。
    chain_pred, chain_ref:
        可选的链过滤; 只在对应结构上生效, 再做残基匹配。
    error_threshold:
        把 per-residue 偏差二值化为"正确/错误"的阈值 (Å), 默认 2.0。
    n_bins:
        ECE / MCE / 可靠性图的分箱数, 默认 10。

    Returns
    -------
    dict
        键包括 ``n_residues`` / ``rmsd`` / ``tm_score`` / ``gdt_ts`` /
        ``gdt_ha`` / ``lddt`` / ``contact_f1`` / ``error_threshold`` /
        ``error_mean`` / ``error_median`` / ``plddt_mean`` / ``ece`` /
        ``mce`` / ``brier`` / ``nll`` / ``auroc`` / ``average_precision`` /
        ``aurc`` / ``reliability`` (list of dict)。

        所有浮点都是 Python ``float``, 无法计算或非有限的指标为 ``None``,
        因此 :func:`save_json` 一定能序列化成功。

    Notes
    -----
    * 只统计**两边都有 CA 且残基身份键 ``(chain, resseq, icode)`` 相同**的
      残基 (见 :func:`foldcheck.pdb_io.align_residues`); 匹配数为 0 时全部
      指标为 ``None``。
    * 置信度取预测结构 CA 原子的 B-factor / 100 (AlphaFold 系列把 pLDDT
      写在 B-factor 列, 值域 0-100)。
    * **残基数 < 3 时不崩**: 相似性指标与校准指标都记为 ``None``, 并在
      ``reason`` 里说明原因 (残基太少时 lDDT 没有残基对, TM-score 的 d0
      也退化, 数值没有意义)。
    """
    pairs_pred, pairs_ref = align_residues(
        pred, ref, chain_a=chain_pred, chain_b=chain_ref
    )
    n_residues = len(pairs_pred)
    if n_residues == 0:
        return _empty_result(
            n_residues,
            error_threshold,
            n_bins,
            "预测结构与参考结构没有可匹配的 CA 残基 (请检查链 ID 与残基编号是否一致, "
            "或用 --chain-pred/--chain-ref 指定链)",
        )

    coords_pred = np.asarray([r.ca for r in pairs_pred], dtype=np.float64)
    coords_ref = np.asarray([r.ca for r in pairs_ref], dtype=np.float64)
    plddt_values = np.asarray(
        [
            float(residue.bfactor.get("CA", residue.mean_bfactor))
            for residue in pairs_pred
        ],
        dtype=np.float64,
    )
    confidence = plddt_values / 100.0

    if n_residues < _MIN_RESIDUES_FOR_METRICS:
        result = _empty_result(
            n_residues,
            error_threshold,
            n_bins,
            "可匹配残基数 = {0} < {1}, 指标统计量太小, 不报告数值".format(
                n_residues, _MIN_RESIDUES_FOR_METRICS
            ),
        )
        # 残基数太少时仍然把能算的平均偏差、平均 pLDDT 报出来, 便于排查输入。
        errors_only, _ = _safe(lambda: per_residue_error(coords_pred, coords_ref))
        if errors_only is not None:
            result["error_mean"] = _finite_or_none(float(np.mean(errors_only)))
            result["error_median"] = _finite_or_none(float(np.median(errors_only)))
        if plddt_values.shape[0] > 0:
            result["plddt_mean"] = _finite_or_none(float(np.mean(plddt_values)))
        return result

    errors = per_residue_error(coords_pred, coords_ref)
    correct = (errors < float(error_threshold)).astype(np.float64)

    tm_value, tm_rmsd, tm_n = tm_score(coords_pred, coords_ref)

    metrics = _calibration_metrics(confidence, correct, n_bins)

    rmsd_value, rmsd_error = _safe(lambda: rmsd(coords_pred, coords_ref))
    gdt_ts_value, gdt_ts_error = _safe(lambda: gdt_ts(coords_pred, coords_ref))
    gdt_ha_value, gdt_ha_error = _safe(lambda: gdt_ha(coords_pred, coords_ref))
    lddt_value, lddt_error = _safe(lambda: lddt(coords_pred, coords_ref))
    contact_value, contact_error = _safe(lambda: contact_map_f1(coords_pred, coords_ref))

    problems = [
        message
        for message in (
            rmsd_error,
            gdt_ts_error,
            gdt_ha_error,
            lddt_error,
            contact_error,
        )
        if message
    ]

    result: Dict[str, Any] = {
        "n_residues": int(n_residues),
        "rmsd": _finite_or_none(rmsd_value),
        "tm_score": _finite_or_none(tm_value),
        "gdt_ts": _finite_or_none(gdt_ts_value),
        "gdt_ha": _finite_or_none(gdt_ha_value),
        "lddt": _finite_or_none(lddt_value),
        "contact_f1": _finite_or_none(contact_value),
        "error_threshold": float(error_threshold),
        "error_mean": _finite_or_none(float(np.mean(errors))),
        "error_median": _finite_or_none(float(np.median(errors))),
        "plddt_mean": _finite_or_none(float(np.mean(plddt_values))),
        "ece": metrics["ece"],
        "mce": metrics["mce"],
        "brier": metrics["brier"],
        "nll": metrics["nll"],
        "auroc": metrics["auroc"],
        "average_precision": metrics["average_precision"],
        "aurc": metrics["aurc"],
        "reliability": metrics["reliability"],
        "n_bins": int(n_bins),
        # 以下三项描述本次评估的实际做法, 便于报告自解释:
        "tm_score_rmsd_aligned": _finite_or_none(tm_rmsd),
        "n_aligned": int(tm_n),
        "n_correct": int(np.count_nonzero(correct > 0.5)),
    }
    if problems:
        result["reason"] = "部分指标计算失败: " + "; ".join(problems)
    return result


def _resolve_calibration_inputs(
    result: Dict[str, Any],
    pred: Structure,
    ref: Structure,
    chain_pred: Optional[str],
    chain_ref: Optional[str],
    error_threshold: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    """重建校准所需的 ``(logits, labels, 错误信息)``。

    置信度必须**在评估时使用的同一批配对残基上**重建, 否则下标会错位。
    这里重新调用 :func:`foldcheck.pdb_io.align_residues` 并核对残基数。
    """
    pairs_pred, pairs_ref = align_residues(
        pred, ref, chain_a=chain_pred, chain_b=chain_ref
    )
    if len(pairs_pred) != int(result.get("n_residues") or 0):
        return None, None, "配对残基数与评估结果不一致, 跳过校准"
    if len(pairs_pred) == 0:
        return None, None, "没有可匹配的 CA 残基, 跳过校准"

    coords_pred = np.asarray([r.ca for r in pairs_pred], dtype=np.float64)
    coords_ref = np.asarray([r.ca for r in pairs_ref], dtype=np.float64)
    plddt_values = np.asarray(
        [float(r.bfactor.get("CA", r.mean_bfactor)) for r in pairs_pred],
        dtype=np.float64,
    )
    confidence = np.clip(plddt_values / 100.0, 0.0, 1.0)
    errors = per_residue_error(coords_pred, coords_ref)
    correct = (errors < float(error_threshold)).astype(np.float64)
    logits = prob_to_logit(confidence)
    return logits, correct, None


def calibrate_pair(
    pred: Structure,
    ref: Structure,
    chain_pred: Optional[str] = None,
    chain_ref: Optional[str] = None,
    error_threshold: float = 2.0,
    n_bins: int = 10,
    n_folds: int = 5,
) -> Dict[str, Any]:
    """在 :func:`evaluate_pair` 基础上做样本外校准评估 (K 折)。

    Parameters
    ----------
    pred, ref, chain_pred, chain_ref, error_threshold, n_bins:
        含义同 :func:`evaluate_pair`。
    n_folds:
        K 折数, 默认 5。残基按**顺序**切成 ``n_folds`` 段 (不 shuffle,
        保证确定性), 每段轮流作为验证集。

    Returns
    -------
    dict
        :func:`evaluate_pair` 的全部键, 外加:

        * ``ece_raw``: 未标定置信度的样本外 ECE (即按原样评估);
        * ``ece_temperature`` / ``brier_temperature`` / ``nll_temperature``:
          K 折温度标定后的样本外指标;
        * ``ece_isotonic`` / ``brier_isotonic`` / ``nll_isotonic``:
          K 折等渗回归后的样本外指标;
        * ``temperature``: 用**全部**残基拟合出的温度 T (便于复用);
        * ``n_folds``: 实际使用的折数。

    Notes
    -----
    **为什么必须 K 折**: 温度 T 与等渗回归的阶梯都是"拟合出来的参数"。
    若在同一批残基上拟合又评估, 训练误差必然低于真实泛化误差, 等渗回归
    甚至可以过拟合到把训练集的错误率压到接近 0, 从而让 ``ece_isotonic``
    假性变好。本函数只在留出折上评估, 所有下标的样本外预测拼成完整长度后
    再统一算 ECE / Brier / NLL。

    实际使用的折数会被自动截断为 ``min(n_folds, 残基数)``; 当残基数 < 2 或
    折数 < 2 时无法交叉验证, 此时直接返回 ``ece_raw`` (等于样本内结果,
    并置 ``cross_validated=False``), 同时把标定指标记为 ``None``。
    """
    result = evaluate_pair(
        pred,
        ref,
        chain_pred=chain_pred,
        chain_ref=chain_ref,
        error_threshold=error_threshold,
        n_bins=n_bins,
    )
    n_residues = int(result.get("n_residues") or 0)
    result["ece_raw"] = result.get("ece")
    result["ece_temperature"] = None
    result["ece_isotonic"] = None
    result["mce_temperature"] = None
    result["mce_isotonic"] = None
    result["brier_temperature"] = None
    result["brier_isotonic"] = None
    result["nll_temperature"] = None
    result["nll_isotonic"] = None
    result["temperature"] = None
    result["n_folds"] = int(n_folds)
    result["cross_validated"] = False

    if n_residues < 2 or int(n_folds) < 2:
        result["calibration_note"] = (
            "残基数 = {0} 或折数 = {1} 不足以做 K 折交叉验证, "
            "只报告未标定的样本内指标".format(n_residues, n_folds)
        )
        return result

    logits, correct, problem = _resolve_calibration_inputs(
        result, pred, ref, chain_pred, chain_ref, error_threshold
    )
    if problem is not None or logits is None or correct is None:
        result["calibration_note"] = problem or "无法重建校准输入"
        return result

    folds = int(min(int(n_folds), n_residues))
    result["n_folds"] = folds
    # 按顺序切分 (不 shuffle): 保证确定性, 且避免相邻残基落入不同集合造成泄漏。
    fold_boundaries = np.linspace(0, n_residues, folds + 1).astype(np.int64)

    predictions_temperature = _sigmoid_prob(logits).copy()
    predictions_isotonic = _sigmoid_prob(logits).copy()
    for fold in range(folds):
        start = int(fold_boundaries[fold])
        end = int(fold_boundaries[fold + 1])
        if end <= start:
            # 理论上不会发生 (folds <= n_residues 时每折至少 1 个残基);
            # 万一发生, 该段保持原始置信度, 而不是留下未初始化的预测值。
            continue
        test_index = np.arange(start, end)
        train_mask = np.ones(n_residues, dtype=bool)
        train_mask[test_index] = False
        train_logits = logits[train_mask]
        train_labels = correct[train_mask]
        if train_logits.shape[0] == 0:
            continue

        scaler = TemperatureScaler().fit(train_logits, train_labels)
        predictions_temperature[test_index] = scaler.transform(logits[test_index])

        isotonic = IsotonicCalibrator().fit(
            _sigmoid_prob(train_logits), train_labels
        )
        predictions_isotonic[test_index] = isotonic.transform(
            _sigmoid_prob(logits[test_index])
        )

    # 注意: 这里评估的**不是**各折自身的表现, 而是全样本上的样本外预测,
    # 因此可以与 ece_raw (全样本上的原始指标) 直接比较。
    result["cross_validated"] = True
    result["ece_temperature"] = _finite_or_none(
        expected_calibration_error(predictions_temperature, correct, n_bins=n_bins)
    )
    result["ece_isotonic"] = _finite_or_none(
        expected_calibration_error(predictions_isotonic, correct, n_bins=n_bins)
    )
    # MCE 也一并给出样本外结果, 使"原始 / 温度标定 / 等渗回归"三列可以完整对比。
    result["mce_temperature"] = _finite_or_none(
        maximum_calibration_error(predictions_temperature, correct, n_bins=n_bins)
    )
    result["mce_isotonic"] = _finite_or_none(
        maximum_calibration_error(predictions_isotonic, correct, n_bins=n_bins)
    )
    result["brier_temperature"] = _finite_or_none(
        brier_score(predictions_temperature, correct)
    )
    result["brier_isotonic"] = _finite_or_none(brier_score(predictions_isotonic, correct))
    result["nll_temperature"] = _finite_or_none(
        negative_log_likelihood(predictions_temperature, correct)
    )
    result["nll_isotonic"] = _finite_or_none(
        negative_log_likelihood(predictions_isotonic, correct)
    )

    # 另外用全部残基拟合一次, 便于把 T 单独汇报出去 (不用于上面的评估)。
    full_scaler = TemperatureScaler().fit(logits, correct)
    result["temperature"] = _finite_or_none(full_scaler.temperature_)
    # 温度标定后的可靠性曲线 (拟合在全样本上, 仅用于画图, 不要用于报告 ECE)。
    result["reliability_temperature"] = _reliability_list(
        full_scaler.transform(logits), correct, n_bins
    )
    return result


def _sigmoid_prob(logits: np.ndarray) -> np.ndarray:
    """内部小工具: logit -> 概率 (避免在 report 层重复 import sigmoid)。"""
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _reliability_list(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int,
) -> List[Dict[str, Any]]:
    """把可靠性曲线转成可 JSON 序列化的 list of dict。"""
    entries: List[Dict[str, Any]] = []
    for entry in reliability_curve(conf, correct, n_bins=n_bins):
        entries.append(
            {
                "bin_lo": float(entry["bin_lo"]),
                "bin_hi": float(entry["bin_hi"]),
                "count": int(entry["count"]),
                "mean_conf": _finite_or_none(entry["mean_conf"]),
                "accuracy": _finite_or_none(entry["accuracy"]),
            }
        )
    return entries


def _format_value(value: Any, digits: int = 4) -> str:
    """把指标值格式化成报告里用的字符串; ``None`` 显示为 ``--``。"""
    if value is None:
        return "--"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number) or math.isinf(number):
        return "--"
    if abs(number) < 1e-12:
        return "0"
    if abs(number) >= 1e6:
        return "{0:.{1}e}".format(number, digits)
    return "{0:.{1}f}".format(number, digits)


def _table(headers: List[str], rows: List[List[str]]) -> List[str]:
    """渲染一个等宽对齐的简单文本表 (纯 ASCII 边框, 避免中英混排错位)。

    表头与数据行都可能含中文, 中文显示宽度是 2, 因此这里用
    :func:`_display_width` 而不是 ``len()`` 来对齐。
    """
    widths = [_display_width(item) for item in headers]
    for row in rows:
        for index, cell in enumerate(row):
            # 第二列 (指标名) 之后允许内容更长, 从而整体宽度自适应。
            widths[index] = max(widths[index], _display_width(cell))
    separator = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [separator]
    header_cells = [
        _pad_right(headers[index], widths[index]) if index == 0 else _pad(headers[index], widths[index])
        for index in range(len(headers))
    ]
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append(separator)
    for row in rows:
        cells = [
            _pad_right(row[index], widths[index]) if index == 0 else _pad(row[index], widths[index])
            for index in range(len(row))
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(separator)
    return lines


def _display_width(text: str) -> int:
    """粗略计算字符串的等宽显示宽度 (CJK 字符按 2 列计)。"""
    width = 0
    for char in text:
        code = ord(char)
        if (
            0x1100 <= code <= 0x115F
            or 0x2E80 <= code <= 0xA4CF
            or 0xAC00 <= code <= 0xD7A3
            or 0xF900 <= code <= 0xFAFF
            or 0xFE30 <= code <= 0xFE6F
            or 0xFF00 <= code <= 0xFF60
            or 0xFFE0 <= code <= 0xFFE6
        ):
            width += 2
        else:
            width += 1
    return width


def _pad(text: str, width: int) -> str:
    """右侧补空格到指定显示宽度。"""
    text = str(text)
    return text + " " * max(0, width - _display_width(text))


def _pad_right(text: str, width: int) -> str:
    """左侧补空格到指定显示宽度 (数字 / 指标名列右对齐更好看)。"""
    text = str(text)
    return " " * max(0, width - _display_width(text)) + text


def format_report(result: Dict[str, Any]) -> str:
    """把 :func:`evaluate_pair` / :func:`calibrate_pair` 的结果渲染成中文文本报告。

    Parameters
    ----------
    result:
        指标字典。

    Returns
    -------
    str
        多行文本, 含"结构相似性指标"与"置信度校准指标"两张表格, 以及一条
        关于校准后 ECE 由 :func:`calibrate_pair` 给出的固定提示。

    Notes
    -----
    报告只呈现数值, **不做任何结论性判断**: 例如 "pLDDT 是否可信" 需要
    使用者结合 ECE 与 ``error_mean`` 自行判断。缺失指标统一显示为 ``--``。
    """
    lines: List[str] = []
    lines.append("=" * 68)
    lines.append("FoldCheck 结构预测质量评估报告")
    lines.append("=" * 68)
    lines.append("可匹配 CA 残基数 (n_residues): {0}".format(result.get("n_residues", "--")))
    lines.append("偏差二值化阈值 (Å): {0}".format(_format_value(result.get("error_threshold"), 2)))
    if result.get("reason"):
        lines.append("【说明】{0}".format(result["reason"]))
    lines.append("")

    lines.append("[1] 结构相似性指标")
    similarity_rows = [
        ["RMSD (Å) ↓", _format_value(result.get("rmsd"))],
        ["TM-score ↑", _format_value(result.get("tm_score"))],
        ["GDT-TS (%) ↑", _format_value(result.get("gdt_ts"), 2)],
        ["GDT-HA (%) ↑", _format_value(result.get("gdt_ha"), 2)],
        ["lDDT ↑", _format_value(result.get("lddt"))],
        ["接触图 F1 ↑", _format_value(result.get("contact_f1"))],
        ["平均残基偏差 (Å) ↓", _format_value(result.get("error_mean"))],
        ["残基偏差中位数 (Å) ↓", _format_value(result.get("error_median"))],
    ]
    lines.extend(_table(["指标", "数值"], similarity_rows))
    lines.append("箭头方向表示 \"好\" 的方向: 上箭头越大越好, 下箭头越小越好。")
    lines.append("")

    lines.append("[2] 置信度校准指标 (pLDDT / 100 作为置信度)")
    calibration_rows = [
        ["平均 pLDDT", _format_value(result.get("plddt_mean"), 2)],
        ["判定为正确的残基数", _format_value(result.get("n_correct"))],
        ["ECE ↓", _format_value(result.get("ece"))],
        ["MCE ↓", _format_value(result.get("mce"))],
        ["Brier ↓", _format_value(result.get("brier"))],
        ["NLL ↓", _format_value(result.get("nll"))],
        ["AUROC ↑", _format_value(result.get("auroc"))],
        ["Average Precision ↑", _format_value(result.get("average_precision"))],
        ["AURC ↓", _format_value(result.get("aurc"))],
    ]
    lines.extend(_table(["指标", "数值"], calibration_rows))

    if result.get("cross_validated"):
        lines.append("")
        lines.append("样本外 (K 折交叉验证) 校准对比:")
        cross_rows = [
            ["ECE (未标定)", _format_value(result.get("ece_raw"))],
            ["ECE (温度标定)", _format_value(result.get("ece_temperature"))],
            ["ECE (等渗回归)", _format_value(result.get("ece_isotonic"))],
            ["MCE (未标定)", _format_value(result.get("mce"))],
            ["MCE (温度标定)", _format_value(result.get("mce_temperature"))],
            ["MCE (等渗回归)", _format_value(result.get("mce_isotonic"))],
            ["Brier (温度标定)", _format_value(result.get("brier_temperature"))],
            ["Brier (等渗回归)", _format_value(result.get("brier_isotonic"))],
            ["NLL (温度标定)", _format_value(result.get("nll_temperature"))],
            ["NLL (等渗回归)", _format_value(result.get("nll_isotonic"))],
            ["拟合温度 T (全样本)", _format_value(result.get("temperature"))],
            ["折数 K", _format_value(result.get("n_folds"))],
        ]
        lines.extend(_table(["指标", "数值"], cross_rows))
    elif result.get("calibration_note"):
        lines.append("")
        lines.append("【校准】{0}".format(result["calibration_note"]))

    reliability = result.get("reliability") or []
    if reliability:
        lines.append("")
        lines.append("可靠性图分箱 (mean_conf -> accuracy):")
        bin_rows = []
        for entry in reliability:
            bin_rows.append(
                [
                    "[{0:.2f}, {1:.2f}]".format(
                        float(entry.get("bin_lo") or 0.0),
                        float(entry.get("bin_hi") or 0.0),
                    ),
                    _format_value(entry.get("count"), 0),
                    _format_value(entry.get("mean_conf")),
                    _format_value(entry.get("accuracy")),
                ]
            )
        lines.extend(_table(["置信度区间", "残基数", "平均置信度", "实际正确率"], bin_rows))

    lines.append("")
    lines.append("【提示】校准后的 ECE (温度标定 / 等渗回归) 需由 calibrate_pair 给出")
    return "\n".join(lines)


def save_json(result: Dict[str, Any], path) -> None:
    """把结果字典写成 UTF-8 JSON 文件 (``ensure_ascii=False``, 缩进 2)。

    非有限浮点数 (``nan`` / ``inf``) 在 :func:`evaluate_pair` 里已经转成
    ``None``, 这里再做一次兜底转换, 保证输出是标准 JSON。
    """
    target = Path(path)
    parent = target.parent
    if str(parent) not in ("", "."):
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(_json_safe(result), handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")


def _json_safe(value: Any) -> Any:
    """递归地把结构里的 numpy 标量 / 非有限浮点转成 JSON 友好类型。"""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return _finite_or_none(float(value))
    if isinstance(value, float):
        return _finite_or_none(value)
    return value


def load_json(path) -> Dict[str, Any]:
    """读取 :func:`save_json` 写出的 JSON 文件。"""
    with open(Path(path), "r", encoding="utf-8") as handle:
        return json.load(handle)


def plot_reliability(result: Dict[str, Any], out_png, title: Optional[str] = None) -> bool:
    """画可靠性曲线 PNG (原始 + 温度标定), 可选功能。

    Parameters
    ----------
    result:
        指标字典, 需要至少含 ``reliability`` 列表; 若有
        ``reliability_temperature`` 则一并画出。
    out_png:
        输出 PNG 路径。
    title:
        图标题; 为 ``None`` 时用默认标题。

    Returns
    -------
    bool
        ``True`` 表示成功写出图片; ``False`` 表示 matplotlib 未安装或绘图
        失败 (只打印提示, **不抛异常**)。

    Notes
    -----
    中文字体在 matplotlib 上极易出现方块乱码, 因此这里用 try/except 包住
    字体设置: 找不到中文字体时自动**降级为英文标签**并继续出图。图片使用
    Agg 后端, 无需图形界面即可在服务器 / CI 上生成。
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[提示] 未安装 matplotlib, 跳过可靠性图输出 (pip install matplotlib)。")
        return False
    except Exception as error:  # noqa: BLE001 - 绘图失败不应影响主流程
        print("[提示] matplotlib 初始化失败, 跳过可靠性图输出: {0}".format(error))
        return False

    reliability = result.get("reliability") or []
    if not reliability:
        print("[提示] 结果里没有可靠性分箱数据, 跳过可靠性图输出。")
        return False

    # 中文字体检测: 直接在 rcParams 里塞一个字体名是**不会报错**的, 找不到时
    # matplotlib 只会在画图时刷一堆 "Glyph missing" 警告并画出一堆方块。
    # 所以这里显式用 fontManager 检查候选字体是否真的存在, 检测不到就整体
    # 降级为英文标签。整段用 try/except 包住, 任何失败都退回英文。
    use_chinese = False
    try:
        from matplotlib import font_manager

        available = {font.name for font in font_manager.fontManager.ttflist}
        chinese_candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]
        chosen = [name for name in chinese_candidates if name in available]
        if chosen:
            matplotlib.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            use_chinese = True
    except Exception:  # noqa: BLE001 - 字体检测失败不应影响出图
        use_chinese = False

    if use_chinese:
        labels = {
            "xlabel": "平均置信度 (mean confidence)",
            "ylabel": "实际正确率 (accuracy)",
            "raw": "原始 pLDDT",
            "temperature": "温度标定后",
            "perfect": "理想校准 y = x",
            "title": "可靠性图 (Reliability diagram)",
            "counts": "分箱残基数",
        }
    else:
        labels = {
            "xlabel": "mean confidence",
            "ylabel": "accuracy",
            "raw": "raw pLDDT",
            "temperature": "temperature-scaled",
            "perfect": "perfect calibration (y = x)",
            "title": "Reliability diagram",
            "counts": "residues per bin",
        }
        print("[提示] 未找到中文字体, 可靠性图改用英文标签 (避免中文乱码)。")

    try:
        figure, (axis, count_axis) = plt.subplots(
            2, 1, figsize=(6.4, 7.2), sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
        mean_conf = [float(entry["mean_conf"]) for entry in reliability]
        accuracy = [float(entry["accuracy"]) for entry in reliability]
        counts = [int(entry["count"]) for entry in reliability]
        bin_centers = [
            0.5 * (float(entry["bin_lo"]) + float(entry["bin_hi"])) for entry in reliability
        ]

        axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label=labels["perfect"])
        axis.plot(
            mean_conf, accuracy, marker="o", linestyle="-", color="#1f77b4",
            label="{0} (ECE={1})".format(
                labels["raw"], _format_value(result.get("ece_raw", result.get("ece")))
            ),
        )
        temperature_curve = result.get("reliability_temperature") or []
        if temperature_curve:
            axis.plot(
                [float(entry["mean_conf"]) for entry in temperature_curve],
                [float(entry["accuracy"]) for entry in temperature_curve],
                marker="s", linestyle="-", color="#d62728",
                label="{0} (ECE={1})".format(
                    labels["temperature"], _format_value(result.get("ece_temperature"))
                ),
            )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel(labels["ylabel"])
        axis.set_title(title if title else labels["title"])
        axis.legend(loc="upper left", fontsize=8)
        axis.grid(alpha=0.3)

        count_axis.bar(bin_centers, counts, width=1.0 / max(len(counts), 1) * 0.8, color="#7f7f7f")
        count_axis.set_xlabel(labels["xlabel"])
        count_axis.set_ylabel(labels["counts"], fontsize=8)
        count_axis.grid(alpha=0.3)

        target = Path(out_png)
        if str(target.parent) not in ("", "."):
            os.makedirs(target.parent, exist_ok=True)
        figure.tight_layout()
        figure.savefig(str(target), dpi=150)
        plt.close(figure)
    except Exception as error:  # noqa: BLE001 - 绘图失败不应影响主流程
        print("[提示] 可靠性图绘制失败, 已跳过: {0}".format(error))
        return False

    print("[提示] 已写出可靠性图: {0}".format(out_png))
    return True
