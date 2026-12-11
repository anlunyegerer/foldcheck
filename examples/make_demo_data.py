"""生成一份合成的 (预测, 参考) 结构对并写出 PDB 文件。

这个脚本是 :func:`foldcheck.synthetic.make_synthetic_pair` 的薄封装:
真正的合成逻辑在 ``foldcheck/synthetic.py`` 里 (包内), 这样
``python -m foldcheck demo`` 不需要导入 ``examples`` 目录。

运行::

    python examples/make_demo_data.py --outdir demo_data --n-residues 120 --seed 0

输出:

* ``<outdir>/synthetic_ref.pdb``   —— 合成参考结构 (CA-only, B-factor 全 0)
* ``<outdir>/synthetic_pred.pdb``  —— 合成预测结构 (B-factor = 合成 pLDDT, 0-100)

**重要**: 这里生成的是**合成数据**, 只用于在没有网络、没有真实数据的
情况下验证 FoldCheck 的完整链路。它不是任何真实蛋白质, 合成 pLDDT 也不是
任何真实模型的输出, 因此**不能**用它评价 AlphaFold / ESMFold 等模型的性能。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许从仓库根目录直接 `python examples/make_demo_data.py` 运行。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from foldcheck.pdb_io import write_pdb  # noqa: E402  (需要先补齐 sys.path)
from foldcheck.synthetic import make_synthetic_pair  # noqa: E402


def main(argv=None) -> int:
    """命令行入口: 生成并写出合成结构对。"""
    parser = argparse.ArgumentParser(
        description="生成 FoldCheck 的合成演示数据 (确定性, 可复现)。",
    )
    parser.add_argument("--outdir", default="demo_data", help="输出目录, 默认 demo_data")
    parser.add_argument("--n-residues", type=int, default=120, help="残基数, 默认 120")
    parser.add_argument("--seed", type=int, default=0, help="随机种子, 默认 0")
    parser.add_argument(
        "--noise-scale", type=float, default=1.6,
        help="预测结构的噪声尺度 (Å), 默认 1.6",
    )
    args = parser.parse_args(argv)

    prediction, reference = make_synthetic_pair(
        n_residues=args.n_residues,
        seed=args.seed,
        noise_scale=args.noise_scale,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    prediction_path = outdir / "synthetic_pred.pdb"
    reference_path = outdir / "synthetic_ref.pdb"
    write_pdb(prediction, prediction_path)
    write_pdb(reference, reference_path)

    print("已生成合成数据 (仅用于验证工具链路, 不代表任何真实模型性能):")
    print("  参考结构: {0} ({1} 个残基)".format(reference_path, len(reference)))
    print("  预测结构: {0} ({1} 个残基, B-factor 列 = 合成 pLDDT)".format(
        prediction_path, len(prediction)))
    print()
    print("下一步可以运行:")
    print("  python -m foldcheck eval  --pred {0} --ref {1}".format(prediction_path, reference_path))
    print("  python -m foldcheck calib --pred {0} --ref {1}".format(prediction_path, reference_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
