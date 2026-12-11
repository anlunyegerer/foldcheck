"""可选的真实数据脚本: 从 AlphaFold DB 与 RCSB PDB 下载结构并做评估/校准。

用法::

    python examples/fetch_real.py
    python examples/fetch_real.py --uniprot P00533 --pdb-id 1M17 --outdir real_data

流程
----
1. GET ``https://alphafold.ebi.ac.uk/api/prediction/{uniprot}`` 拿预测元数据
   JSON, 从中取 ``pdbUrl``, 下载 AlphaFold 预测结构 (pLDDT 在 B-factor 列);
2. GET ``https://files.rcsb.org/download/{pdbid}.pdb`` 下载对应实验结构;
3. 用 :func:`foldcheck.report.calibrate_pair` 做评估 + K 折样本外校准,
   打印报告, 并写出 JSON (装了 matplotlib 还会写出可靠性图)。

**重要: 链对应关系需要人工确认。**
脚本不做任何序列比对, 默认取**第一条链**; 它在运行时会打印两条结构各自的
链 ID 与残基数, 请人工核对后再采用结果。如果链 ID 或残基编号不一致, 请用
::

    python -m foldcheck calib --pred <alphafold.pdb> --ref <rcsb.pdb> \\
        --chain-pred A --chain-ref B

手动指定, 或先把参考结构重新编号。实验结构里常有缺失残基、异源残基、
多条链与插入码, 这些都会影响可匹配残基数, 报告里的 ``n_residues`` 就是
最终真正参与计算的残基数。

网络失败 (DNS 解析失败 / 超时 / HTTP 错误) 会被捕获并打印中文提示, 脚本
返回 1, **不会**抛出异常栈。本脚本只是可选的便利脚本: FoldCheck 本身在
零网络环境下即可完整运行 (见 ``examples/run_demo.py``)。
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

# 允许从仓库根目录直接 `python examples/fetch_real.py` 运行。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from foldcheck.pdb_io import (  # noqa: E402  (需要先补齐 sys.path)
    Structure,
    read_dbref,
    read_pdb,
    remap_to_database,
)
from foldcheck.report import calibrate_pair, format_report, plot_reliability, save_json  # noqa: E402

ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
RCSB_DOWNLOAD = "https://files.rcsb.org/download/{pdb_id}.pdb"
DEFAULT_TIMEOUT = 30.0
_USER_AGENT = "FoldCheck/0.1.0 (educational structural-bioinformatics tool)"


def _http_get(url: str, timeout: float = DEFAULT_TIMEOUT) -> bytes:
    """GET 一个 URL 并返回响应体; 网络/HTTP 错误由调用方统一处理。"""
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - 固定 https 地址
        return response.read()


def fetch_alphafold_pdb(uniprot: str, outdir: Path) -> Optional[Path]:
    """下载 AlphaFold DB 的预测结构 PDB; 失败时打印提示并返回 ``None``。"""
    api_url = ALPHAFOLD_API.format(uniprot=uniprot)
    print("[1/2] 查询 AlphaFold DB: {0}".format(api_url))
    try:
        payload = _http_get(api_url)
    except urllib.error.HTTPError as error:
        print(
            "[错误] AlphaFold DB 返回 HTTP {0} ({1})。请确认 UniProt 编号 "
            "'{2}' 在 AlphaFold DB 中存在 (例如 P00533 = EGFR)。".format(
                error.code, error.reason, uniprot
            ),
            file=sys.stderr,
        )
        return None
    except urllib.error.URLError as error:
        # urllib 会把底层超时包装成 URLError(socket.timeout), 所以这里先判断
        # error.reason 是不是 socket.timeout, 再决定打超时提示还是通用网络提示。
        # (socket.timeout 是 OSError 的子类但不是 URLError 的子类, 因此后面那个
        #  `except socket.timeout` 分支只兜住没被 urllib 包装过的裸超时。)
        if isinstance(getattr(error, "reason", None), socket.timeout):
            print("[错误] 连接 AlphaFold DB 超时, 请稍后重试或检查网络。", file=sys.stderr)
            return None
        print(
            "[错误] 无法连接 AlphaFold DB ({0})。请检查网络/代理设置后重试; "
            "离线时可以用 `python examples/run_demo.py` 跑合成数据演示。".format(error.reason),
            file=sys.stderr,
        )
        return None
    except socket.timeout:
        print("[错误] 连接 AlphaFold DB 超时, 请稍后重试或检查网络。", file=sys.stderr)
        return None
    except OSError as error:
        print("[错误] 访问 AlphaFold DB 失败: {0}".format(error), file=sys.stderr)
        return None

    try:
        records = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        print("[错误] AlphaFold DB 返回的内容不是合法 JSON: {0}".format(error), file=sys.stderr)
        return None

    if isinstance(records, dict):
        records = [records]
    pdb_url = None
    if isinstance(records, list):
        for record in records:
            if isinstance(record, dict) and record.get("pdbUrl"):
                pdb_url = str(record["pdbUrl"])
                break
    if not pdb_url:
        print(
            "[错误] AlphaFold DB 的响应里没有 pdbUrl 字段。"
            "可能是该条目只有 mmCIF (FoldCheck 不支持 mmCIF)。",
            file=sys.stderr,
        )
        return None

    print("    下载预测结构: {0}".format(pdb_url))
    try:
        content = _http_get(pdb_url)
    except (urllib.error.URLError, socket.timeout, OSError) as error:
        print("[错误] 下载 AlphaFold 预测结构失败: {0}".format(error), file=sys.stderr)
        return None

    target = outdir / "alphafold_{0}.pdb".format(uniprot)
    target.write_bytes(content)
    print("    已保存: {0}".format(target))
    return target


def fetch_rcsb_pdb(pdb_id: str, outdir: Path) -> Optional[Path]:
    """下载 RCSB 的实验结构 PDB; 失败时打印提示并返回 ``None``。"""
    url = RCSB_DOWNLOAD.format(pdb_id=pdb_id.upper())
    print("[2/2] 下载实验结构: {0}".format(url))
    try:
        content = _http_get(url)
    except urllib.error.HTTPError as error:
        print(
            "[错误] RCSB 返回 HTTP {0} ({1})。请确认 PDB ID '{2}' 正确 (4 位字符)。".format(
                error.code, error.reason, pdb_id
            ),
            file=sys.stderr,
        )
        return None
    except urllib.error.URLError as error:
        if isinstance(getattr(error, "reason", None), socket.timeout):
            print("[错误] 下载 RCSB 结构超时, 请稍后重试或检查网络。", file=sys.stderr)
            return None
        print(
            "[错误] 无法连接 RCSB ({0})。请检查网络/代理设置后重试。".format(error.reason),
            file=sys.stderr,
        )
        return None
    except socket.timeout:
        print("[错误] 下载 RCSB 结构超时, 请稍后重试或检查网络。", file=sys.stderr)
        return None
    except OSError as error:
        print("[错误] 访问 RCSB 失败: {0}".format(error), file=sys.stderr)
        return None

    target = outdir / "{0}.pdb".format(pdb_id.lower())
    target.write_bytes(content)
    print("    已保存: {0}".format(target))
    return target


def _print_chain_summary(name: str, structure: Structure) -> None:
    """打印每个链的残基数, 供使用者人工确认链的对应关系。"""
    for chain_id in structure.chains():
        chain_structure = structure.chain(chain_id)
        print(
            "    {0} 链 '{1}': {2} 个残基 (含 CA {3} 个)".format(
                name, chain_id, len(chain_structure), len(chain_structure.ca_residues())
            )
        )


def _first_chain_id(structure: Structure) -> Optional[str]:
    """返回结构里的第一条链 ID (没有链时返回 ``None``)。"""
    chains = structure.chains()
    return chains[0] if chains else None


def main(argv=None) -> int:
    """下载真实数据并做评估; 任何网络问题都返回 1 而不是抛栈。"""
    parser = argparse.ArgumentParser(
        description="从 AlphaFold DB + RCSB 下载一对结构并做评估/校准 (可选功能, 需要网络)。",
    )
    parser.add_argument("--uniprot", default="P00533", help="UniProt 编号, 默认 P00533 (EGFR)")
    parser.add_argument("--pdb-id", default="1M17", help="RCSB PDB ID, 默认 1M17 (EGFR 激酶域)")
    parser.add_argument("--outdir", default="real_data", help="下载与输出目录, 默认 real_data")
    parser.add_argument("--bins", type=int, default=10, help="校准分箱数, 默认 10")
    parser.add_argument("--threshold", type=float, default=2.0, help="偏差二值化阈值 (Å), 默认 2.0")
    parser.add_argument("--folds", type=int, default=5, help="K 折折数, 默认 5")
    parser.add_argument(
        "--chain-pred", default=None,
        help="预测结构使用的链 ID; 默认取第一条链 (请人工核对)",
    )
    parser.add_argument(
        "--chain-ref", default=None,
        help="参考结构使用的链 ID; 默认取第一条链 (请人工核对)",
    )
    parser.add_argument("--no-plot", action="store_true", help="不生成可靠性图")
    parser.add_argument(
        "--no-remap",
        action="store_true",
        help="跳过 DBREF 编号换算 (默认会按参考结构的 DBREF 把编号换算到 UniProt)",
    )
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    alphafold_path = fetch_alphafold_pdb(args.uniprot, outdir)
    if alphafold_path is None:
        return 1
    rcsb_path = fetch_rcsb_pdb(args.pdb_id, outdir)
    if rcsb_path is None:
        return 1

    try:
        prediction = read_pdb(alphafold_path)
        reference = read_pdb(rcsb_path)
    except OSError as error:
        print("[错误] 解析下载到的 PDB 文件失败: {0}".format(error), file=sys.stderr)
        return 1

    print()
    print("请在采用结果前人工核对链的对应关系 (本脚本不做序列比对):")
    _print_chain_summary("预测 (AlphaFold {0})".format(args.uniprot), prediction)
    _print_chain_summary("参考 (PDB {0})".format(args.pdb_id.upper()), reference)

    # 关键一步: 用参考结构的 DBREF 记录把它的编号换算到 UniProt 编号。
    # AlphaFold 输出用的是 UniProt **全长**编号, 而实验结构往往用**构建体自身**
    # 的编号; 直接按编号匹配会整体错位 (例如 1M17 的 671 其实是 UniProt 695,
    # 错开 24 个残基), 得到的 RMSD / TM-score 完全是噪声, 却看不出异常。
    if not args.no_remap:
        references = read_dbref(rcsb_path)
        reference, notes = remap_to_database(reference, references, accession=args.uniprot)
        print("编号换算 (依据参考结构的 DBREF 记录):")
        for note in notes:
            print("    {0}".format(note))
    else:
        print("已按 --no-remap 跳过 DBREF 编号换算 (编号体系不一致时结果将失真)。")

    chain_pred = args.chain_pred if args.chain_pred is not None else _first_chain_id(prediction)
    chain_ref = args.chain_ref if args.chain_ref is not None else _first_chain_id(reference)
    print(
        "    本次实际使用: 预测链 '{0}'  x  参考链 '{1}'".format(chain_pred, chain_ref)
    )
    print(
        "    注意: 实验结构常有多条链、缺失残基与异源残基; 若链 ID 或残基编号仍不一致, "
        "请用 --chain-pred/--chain-ref 指定, 或先用 --no-remap 检查未换算时的表现。"
    )
    print()

    try:
        result = calibrate_pair(
            prediction,
            reference,
            chain_pred=chain_pred,
            chain_ref=chain_ref,
            error_threshold=args.threshold,
            n_bins=args.bins,
            n_folds=args.folds,
        )
    except Exception as error:  # noqa: BLE001 - 脚本层面兜底, 不向使用者抛栈
        print("[错误] 评估过程出错: {0}: {1}".format(type(error).__name__, error), file=sys.stderr)
        return 1

    print(format_report(result))

    json_path = outdir / "report_{0}_{1}.json".format(args.uniprot, args.pdb_id.lower())
    save_json(result, json_path)
    print("[提示] 已写出 JSON: {0}".format(json_path))

    if not args.no_plot:
        plot_reliability(
            result, outdir / "reliability_{0}_{1}.png".format(args.uniprot, args.pdb_id.lower())
        )

    if int(result.get("n_residues") or 0) == 0:
        print(
            "[错误] 两条结构没有可匹配的 CA 残基。请检查链 ID 与残基编号, "
            "用 --chain-pred/--chain-ref 指定正确的链。",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
