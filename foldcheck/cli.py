"""FoldCheck 命令行入口。

三个子命令::

    foldcheck eval  --pred pred.pdb --ref ref.pdb [--chain-pred A --chain-ref A] [--json out.json]
    foldcheck calib --pred pred.pdb --ref ref.pdb [--bins 10] [--threshold 2.0] [--folds 5]
                    [--json out.json] [--plot out.png]
    foldcheck demo  [--outdir demo_out] [--seed 0]

也支持 ``python -m foldcheck ...`` (见 :mod:`foldcheck.__main__`)。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .pdb_io import Structure, read_pdb, write_pdb
from .report import calibrate_pair, evaluate_pair, format_report, plot_reliability, save_json
from .synthetic import make_synthetic_pair

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """构造 ``argparse`` 解析器 (独立成函数以便测试与文档复用)。"""
    parser = argparse.ArgumentParser(
        prog="foldcheck",
        description=(
            "FoldCheck: 蛋白质结构预测质量评估与置信度校准 (纯 CPU, 仅依赖 numpy)。"
            "支持 RMSD / TM-score / GDT-TS / GDT-HA / lDDT / 接触图 F1, "
            "以及 pLDDT 的可靠性图 / ECE / MCE / Brier / NLL / AUROC / AP / AURC "
            "与温度标定、等渗回归后处理。"
        ),
    )
    parser.add_argument("--version", action="version", version="foldcheck {0}".format(__version__))
    subparsers = parser.add_subparsers(dest="command", metavar="{eval,calib,demo}")

    # ---- eval -------------------------------------------------------------
    eval_parser = subparsers.add_parser(
        "eval",
        help="评估预测结构与参考结构的相似性 + 原始置信度校准指标",
        description="读入两个 PDB 文件, 按残基一一对应计算结构相似性与校准指标。",
    )
    eval_parser.add_argument("--pred", required=True, help="预测结构 PDB 路径 (含 pLDDT 的 B-factor)")
    eval_parser.add_argument("--ref", required=True, help="参考 (实验) 结构 PDB 路径")
    eval_parser.add_argument("--chain-pred", default=None, help="只评估预测结构的该链, 如 A")
    eval_parser.add_argument("--chain-ref", default=None, help="只评估参考结构的该链, 如 A")
    eval_parser.add_argument(
        "--threshold", type=float, default=2.0,
        help="把残基偏差二值化为正确/错误的阈值 (Å), 默认 2.0",
    )
    eval_parser.add_argument("--bins", type=int, default=10, help="校准分箱数, 默认 10")
    eval_parser.add_argument("--json", default=None, help="把结果写成 JSON 文件的路径")

    # ---- calib ------------------------------------------------------------
    calib_parser = subparsers.add_parser(
        "calib",
        help="在 eval 基础上做 K 折样本外校准对比 (温度标定 / 等渗回归)",
        description=(
            "先做与 eval 相同的评估, 再用 K 折交叉验证给出样本外的 ECE / Brier / NLL, "
            "并对比温度标定与等渗回归的效果。"
        ),
    )
    calib_parser.add_argument("--pred", required=True, help="预测结构 PDB 路径 (含 pLDDT 的 B-factor)")
    calib_parser.add_argument("--ref", required=True, help="参考 (实验) 结构 PDB 路径")
    calib_parser.add_argument("--chain-pred", default=None, help="只评估预测结构的该链, 如 A")
    calib_parser.add_argument("--chain-ref", default=None, help="只评估参考结构的该链, 如 A")
    calib_parser.add_argument("--bins", type=int, default=10, help="校准分箱数, 默认 10")
    calib_parser.add_argument(
        "--threshold", type=float, default=2.0,
        help="把残基偏差二值化为正确/错误的阈值 (Å), 默认 2.0",
    )
    calib_parser.add_argument(
        "--folds", type=int, default=5,
        help="K 折交叉验证的折数, 默认 5 (按残基顺序切分, 不 shuffle)",
    )
    calib_parser.add_argument("--json", default=None, help="把结果写成 JSON 文件的路径")
    calib_parser.add_argument(
        "--plot", default=None,
        help="可靠性图 PNG 输出路径 (需要可选依赖 matplotlib, 未安装时会给出提示并跳过)",
    )

    # ---- demo -------------------------------------------------------------
    demo_parser = subparsers.add_parser(
        "demo",
        help="用内置合成数据跑通完整流程 (零网络, 不需要任何外部数据)",
        description=(
            "在 outdir 下生成合成的 pred.pdb / ref.pdb, 然后执行 calib 流程并打印报告。"
            "合成数据仅用于验证工具链路, 不代表任何真实模型的性能。"
        ),
    )
    demo_parser.add_argument(
        "--outdir", default="demo_out",
        help="输出目录 (会被创建), 默认 demo_out",
    )
    demo_parser.add_argument(
        "--seed", type=int, default=0,
        help="合成数据随机种子, 默认 0 (同一种子结果完全可复现)",
    )
    demo_parser.add_argument("--n-residues", type=int, default=120, help="合成残基数, 默认 120")
    demo_parser.add_argument("--bins", type=int, default=10, help="校准分箱数, 默认 10")
    demo_parser.add_argument(
        "--threshold", type=float, default=2.0,
        help="偏差二值化阈值 (Å), 默认 2.0",
    )
    demo_parser.add_argument("--folds", type=int, default=5, help="K 折折数, 默认 5")
    demo_parser.add_argument(
        "--plot", default=None,
        help="可靠性图 PNG 输出路径; 默认为 <outdir>/reliability.png",
    )
    return parser


def _load_structure(path_text: str) -> Optional[Structure]:
    """读一个 PDB 文件; 失败时打印中文错误并返回 ``None`` (不抛栈)。"""
    path = Path(path_text)
    if not path.exists():
        print("[错误] 找不到文件: {0}".format(path_text), file=sys.stderr)
        return None
    if path.is_dir():
        print("[错误] 这是一个目录而不是 PDB 文件: {0}".format(path_text), file=sys.stderr)
        return None
    try:
        structure = read_pdb(path)
    except OSError as error:
        print("[错误] 读取文件失败: {0} ({1})".format(path_text, error), file=sys.stderr)
        return None
    if len(structure.ca_residues()) == 0:
        print(
            "[错误] {0} 里没有解析到任何含 CA 原子的 ATOM 记录。"
            "请确认这是 PDB 格式 (FoldCheck 不支持 mmCIF), 且 CA 原子存在。".format(path_text),
            file=sys.stderr,
        )
        return None
    return structure


def _validate_common_args(args: argparse.Namespace) -> Optional[str]:
    """校验与指标定义相关的数值参数; 返回错误信息或 ``None``。"""
    if int(args.bins) < 1:
        return "--bins 必须 >= 1, 实际为 {0}".format(args.bins)
    if float(args.threshold) <= 0.0:
        # 阈值 <= 0 时所有残基都会被判为"错误", 校准指标没有意义。
        return "--threshold 必须 > 0, 实际为 {0}".format(args.threshold)
    folds = getattr(args, "folds", None)
    if folds is not None and int(folds) < 1:
        return "--folds 必须 >= 1, 实际为 {0}".format(folds)
    return None


def _print_chain_summary(name: str, structure: Structure) -> None:
    """打印各链的残基数, 便于使用者人工核对链的对应关系。"""
    parts: List[str] = []
    for chain_id in structure.chains():
        chain_structure = structure.chain(chain_id)
        parts.append(
            "链 '{0}': {1} 个残基 (其中含 CA {2} 个)".format(
                chain_id, len(chain_structure), len(chain_structure.ca_residues())
            )
        )
    print("[{0}] {1}".format(name, "; ".join(parts) if parts else "没有残基"))


def _run_eval(args: argparse.Namespace) -> int:
    """``eval`` 子命令。"""
    problem = _validate_common_args(args)
    if problem is not None:
        print("[错误] {0}".format(problem), file=sys.stderr)
        return 2
    pred = _load_structure(args.pred)
    if pred is None:
        return 2
    ref = _load_structure(args.ref)
    if ref is None:
        return 2

    _print_chain_summary("预测结构", pred)
    _print_chain_summary("参考结构", ref)

    result = evaluate_pair(
        pred,
        ref,
        chain_pred=args.chain_pred,
        chain_ref=args.chain_ref,
        error_threshold=args.threshold,
        n_bins=args.bins,
    )
    print(format_report(result))
    if args.json:
        save_json(result, args.json)
        print("[提示] 已写出 JSON: {0}".format(args.json))
    return 0 if int(result.get("n_residues") or 0) > 0 else 3


def _run_calib(args: argparse.Namespace) -> int:
    """``calib`` 子命令。"""
    problem = _validate_common_args(args)
    if problem is not None:
        print("[错误] {0}".format(problem), file=sys.stderr)
        return 2
    pred = _load_structure(args.pred)
    if pred is None:
        return 2
    ref = _load_structure(args.ref)
    if ref is None:
        return 2

    _print_chain_summary("预测结构", pred)
    _print_chain_summary("参考结构", ref)

    result = calibrate_pair(
        pred,
        ref,
        chain_pred=args.chain_pred,
        chain_ref=args.chain_ref,
        error_threshold=args.threshold,
        n_bins=args.bins,
        n_folds=args.folds,
    )
    print(format_report(result))
    if args.json:
        save_json(result, args.json)
        print("[提示] 已写出 JSON: {0}".format(args.json))
    if args.plot:
        plot_reliability(result, args.plot)
    return 0 if int(result.get("n_residues") or 0) > 0 else 3


def _run_demo(args: argparse.Namespace) -> int:
    """``demo`` 子命令: 生成合成数据 -> 写出 PDB -> 评估 + 校准 -> 报告。"""
    problem = _validate_common_args(args)
    if problem is not None:
        print("[错误] {0}".format(problem), file=sys.stderr)
        return 2
    if int(args.n_residues) < 3:
        # 3 个残基以下没有统计意义 (evaluate_pair 会把指标记为 None),
        # 与其打印一堆 "--", 不如直接告诉使用者换个参数。
        print(
            "[错误] --n-residues 至少要为 3 (实际为 {0}); "
            "残基太少时各项指标没有统计意义。".format(args.n_residues),
            file=sys.stderr,
        )
        return 2

    outdir = Path(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    prediction, reference = make_synthetic_pair(
        n_residues=int(args.n_residues),
        seed=int(args.seed),
    )
    prediction_path = outdir / "synthetic_pred.pdb"
    reference_path = outdir / "synthetic_ref.pdb"
    write_pdb(prediction, prediction_path)
    write_pdb(reference, reference_path)

    print("FoldCheck demo: 使用**合成数据**验证工具链路 (不代表任何真实模型性能)。")
    print("[提示] 已写出合成结构: {0} / {1}".format(prediction_path, reference_path))
    print("[提示] 合成 pLDDT 写在预测结构的 B-factor 列 (值域 0-100)。")
    print()

    result: Dict[str, Any] = calibrate_pair(
        prediction,
        reference,
        error_threshold=args.threshold,
        n_bins=args.bins,
        n_folds=args.folds,
    )
    print(format_report(result))

    json_path = outdir / "report.json"
    save_json(result, json_path)
    print("[提示] 已写出 JSON: {0}".format(json_path))

    plot_path = Path(args.plot) if args.plot else outdir / "reliability.png"
    written = plot_reliability(result, plot_path)
    if not written:
        print("[提示] 未生成可靠性图 (matplotlib 不可用或数据不足), 其它输出不受影响。")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """命令行主入口, 返回进程退出码。

    退出码约定: ``0`` 成功; ``1`` 用法错误 (未给子命令); ``2`` 输入文件
    不可用; ``3`` 两结构之间没有任何可匹配的 CA 残基。
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 1
    if args.command == "eval":
        return _run_eval(args)
    if args.command == "calib":
        return _run_calib(args)
    if args.command == "demo":
        return _run_demo(args)
    # argparse 已经在 choices 上做了限制, 走到这里说明解析器被改坏了。
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
