"""一键演示脚本: 合成数据 -> 评估 + K 折校准 -> 文本报告 + JSON + 可靠性图。

从仓库根目录运行::

    python examples/run_demo.py
    python examples/run_demo.py --outdir demo_out --n-residues 120 --seed 0

预期行为
--------
1. 用 :func:`foldcheck.synthetic.make_synthetic_pair` 生成一对**合成**的
   (预测, 参考) 结构, 并写到 ``<outdir>/synthetic_pred.pdb`` 与
   ``<outdir>/synthetic_ref.pdb``;
2. 调 :func:`foldcheck.report.calibrate_pair` 做结构相似性评估 + 5 折样本外
   校准对比;
3. 把 :func:`foldcheck.report.format_report` 的中文报告打印到标准输出;
4. 写出 ``<outdir>/report.json``;
5. 如果装了 matplotlib (可选依赖), 额外写出 ``<outdir>/reliability.png``;
   没装则打印提示并跳过, 不影响其它输出。

脚本不访问网络、不需要任何外部数据文件, 全程纯 CPU。

**声明**: 演示用的结构是合成的, 输出里的 RMSD / lDDT / ECE 等数字只反映
"FoldCheck 在给定输入上的计算结果", **不代表**任何真实模型的性能。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许从仓库根目录直接 `python examples/run_demo.py` 运行: 把仓库根
# (也就是本文件所在目录的上一级) 插到 sys.path 最前面。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from foldcheck.pdb_io import write_pdb  # noqa: E402  (需要先补齐 sys.path)
from foldcheck.report import calibrate_pair, format_report, plot_reliability, save_json  # noqa: E402
from foldcheck.synthetic import make_synthetic_pair  # noqa: E402


def main(argv=None) -> int:
    """运行演示流程, 返回进程退出码 (0 表示成功)。"""
    parser = argparse.ArgumentParser(description="FoldCheck 一键演示 (合成数据, 无需网络)。")
    parser.add_argument("--outdir", default="demo_out", help="输出目录, 默认 ./demo_out")
    parser.add_argument("--n-residues", type=int, default=120, help="合成残基数, 默认 120")
    parser.add_argument("--seed", type=int, default=0, help="随机种子, 默认 0")
    parser.add_argument("--bins", type=int, default=10, help="校准分箱数, 默认 10")
    parser.add_argument("--threshold", type=float, default=2.0, help="偏差二值化阈值 (Å), 默认 2.0")
    parser.add_argument("--folds", type=int, default=5, help="K 折折数, 默认 5")
    parser.add_argument("--no-plot", action="store_true", help="不生成可靠性图")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("FoldCheck 演示 (合成数据; 不代表任何真实模型性能)")
    print("=" * 68)

    prediction, reference = make_synthetic_pair(
        n_residues=args.n_residues,
        seed=args.seed,
    )
    prediction_path = outdir / "synthetic_pred.pdb"
    reference_path = outdir / "synthetic_ref.pdb"
    write_pdb(prediction, prediction_path)
    write_pdb(reference, reference_path)
    print("已写出合成结构:")
    print("  参考结构: {0}".format(reference_path))
    print("  预测结构: {0}  (B-factor 列 = 合成 pLDDT)".format(prediction_path))
    print()

    result = calibrate_pair(
        prediction,
        reference,
        error_threshold=args.threshold,
        n_bins=args.bins,
        n_folds=args.folds,
    )
    print(format_report(result))
    print()

    json_path = outdir / "report.json"
    save_json(result, json_path)
    print("已写出 JSON 报告: {0}".format(json_path))

    if not args.no_plot:
        plot_path = outdir / "reliability.png"
        if not plot_reliability(result, plot_path):
            print("未生成可靠性图 (matplotlib 不可用或分箱数据不足); 其它输出不受影响。")

    print()
    print("完成。JSON 报告与可靠性图 (若生成) 都在 {0} 目录下。".format(outdir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
