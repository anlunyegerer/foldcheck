"""FoldCheck -- 蛋白质结构预测质量评估与置信度校准工具.

FoldCheck 是一个轻量、纯 CPU、只依赖 ``numpy`` 的命令行工具包, 用于:

* 评估预测结构 (AlphaFold / ESMFold / ...) 与参考结构之间的相似性
  (RMSD / TM-score / GDT-TS / GDT-HA / lDDT / 接触图 F1);
* 检验并校准模型自带的置信度分数 pLDDT
  (可靠性图 / ECE / MCE / Brier / NLL / AUROC / AP / AURC,
  以及温度标定与等渗回归后处理)。

本包不包含任何网络请求逻辑, 内置合成数据即可完整跑通全部流程。

模块一览
--------
``foldcheck.pdb_io``
    最小可用的 PDB 定宽格式解析器 / 写出器。
``foldcheck.metrics``
    纯 numpy 实现的结构相似性指标。
``foldcheck.calibration``
    纯 numpy 实现的置信度校准指标与后处理方法。
``foldcheck.synthetic``
    确定性合成数据生成器 (仅用于验证工具链路)。
``foldcheck.report``
    端到端评估 / 校准流程与报告渲染。
``foldcheck.cli``
    命令行入口。
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Baozhijie"

__all__ = ["__version__", "__author__"]
