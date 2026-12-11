"""最小可用的 PDB 解析器与写出器.

设计目标
--------
只做一件事: 把 PDB 文件里我们真正需要的坐标与 B-factor 读进来, 并能把
内存中的结构写回一个**列位置合法**的 PDB 文件。不处理 mmCIF, 不处理
多模型 (MODEL/ENDMDL), 不处理二级结构, 不处理对称操作。

关于 pLDDT
----------
AlphaFold / ESMFold / ColabFold 等模型输出的 PDB 文件把 per-residue 的
pLDDT (predicted local distance difference test) 直接写在 **B-factor 列**
(第 61-66 列, 0-based 切片 ``line[60:66]``) 上, 取值 0-100。
本模块的 :meth:`Residue.mean_bfactor` 与 :meth:`Structure.plddt` 就是把
这一列当作置信度读取的, 因此 ``plddt`` 返回值域为 0-100 (与模型输出一致),
下游 :mod:`foldcheck.calibration` 会再除以 100 映射到 [0, 1]。

关于列宽
--------
PDB 格式是**定宽**的, 所以解析必须用切片 ``line[12:16]`` 之类的写法,
绝对不能用 ``line.split()``: 原子名可能以数字开头并与残基名粘连, 坐标可能
是负号紧贴前一个字段, 用 split() 会静默错位。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

__all__ = [
    "Residue",
    "Structure",
    "DbRef",
    "read_pdb",
    "write_pdb",
    "align_residues",
    "read_dbref",
    "remap_to_database",
]

# PDB 定宽格式的列区间 (Python 切片, 0-based 左闭右开)。
#   ATOM       c1-c6   -> [0:6]
#   serial     c7-c11  -> [6:11]
#   atom name  c13-c16 -> [12:16]
#   resName    c18-c20 -> [17:20]
#   chainID    c22     -> [21:22]
#   resSeq     c23-c26 -> [22:26]
#   iCode      c27     -> [26:27]
#   x          c31-c38 -> [30:38]
#   y          c39-c46 -> [38:46]
#   z          c47-c54 -> [46:54]
#   occupancy  c55-c60 -> [54:60]
#   tempFactor c61-c66 -> [60:66]
_COL_RECORD = slice(0, 6)
_COL_ATOM_NAME = slice(12, 16)
_COL_RES_NAME = slice(17, 20)
_COL_CHAIN = slice(21, 22)
_COL_RES_SEQ = slice(22, 26)
_COL_I_CODE = slice(26, 27)
_COL_X = slice(30, 38)
_COL_Y = slice(38, 46)
_COL_Z = slice(46, 54)
_COL_BFACTOR = slice(60, 66)

# 一行 ATOM/HETATM 记录至少要覆盖到 B-factor 列 (c66) 才认为可解析。
_MIN_LINE_LEN = 66


@dataclass
class Residue:
    """一个残基 (以 ``(chain, resseq, icode)`` 为唯一身份)。

    Attributes
    ----------
    chain:
        链 ID, 单个字符 (如 ``"A"``); 未知时为 ``" "``。
    resseq:
        残基序号 (PDB 第 23-26 列)。
    icode:
        插入码 (PDB 第 27 列), 通常是 ``" "``。
    resname:
        三字母残基名 (如 ``"ALA"``)。
    atoms:
        原子名 -> 坐标, 每个坐标是 ``(3,)`` 的 ``float64`` 数组。
    bfactor:
        原子名 -> B-factor (对预测结构而言就是 pLDDT, 值域 0-100)。
    """

    chain: str
    resseq: int
    icode: str
    resname: str
    atoms: Dict[str, np.ndarray] = field(default_factory=dict)
    bfactor: Dict[str, float] = field(default_factory=dict)

    @property
    def ca(self) -> Optional[np.ndarray]:
        """CA (alpha carbon) 原子坐标 ``(3,)``; 没有 CA 原子时返回 ``None``。"""
        return self.atoms.get("CA")

    @property
    def mean_bfactor(self) -> float:
        """所有原子 B-factor 的算术平均; 没有任何原子时返回 ``0.0``。"""
        if not self.bfactor:
            return 0.0
        return float(sum(self.bfactor.values()) / len(self.bfactor))

    @property
    def key(self) -> Tuple[str, int, str]:
        """残基身份键 ``(chain, resseq, icode)``。"""
        return (self.chain, self.resseq, self.icode)


@dataclass
class Structure:
    """一组残基; 可以代表整条链、某个链的切片, 或一次评估用的子集。"""

    residues: List[Residue] = field(default_factory=list)
    source: str = ""

    def chains(self) -> List[str]:
        """按首次出现顺序返回去重后的链 ID 列表。"""
        seen: List[str] = []
        for res in self.residues:
            if res.chain not in seen:
                seen.append(res.chain)
        return seen

    def chain(self, chain_id: str) -> "Structure":
        """返回只含指定链的新 :class:`Structure` (不修改自身)。"""
        return Structure(
            residues=[r for r in self.residues if r.chain == chain_id],
            source=self.source,
        )

    def ca_residues(self) -> List[Residue]:
        """按原顺序返回含有 CA 原子的残基列表。"""
        return [r for r in self.residues if r.ca is not None]

    def ca_coords(self) -> np.ndarray:
        """CA 坐标矩阵 ``(N, 3)`` ``float64``; 没有 CA 时返回 ``(0, 3)``。"""
        coords = [np.asarray(r.ca, dtype=np.float64).reshape(3) for r in self.ca_residues()]
        if not coords:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(coords, dtype=np.float64)

    def plddt(self) -> np.ndarray:
        """每个含 CA 残基的 pLDDT ``(N,)``, 取自 CA 原子的 B-factor。

        AlphaFold 系列模型把 pLDDT 写在 B-factor 列, 值域 0-100。
        如果某个残基缺少 CA 的 B-factor 记录, 则回退到该残基所有原子的
        B-factor 均值 (:attr:`Residue.mean_bfactor`)。
        """
        values: List[float] = []
        for res in self.ca_residues():
            value = res.bfactor.get("CA", res.mean_bfactor)
            values.append(float(value))
        return np.asarray(values, dtype=np.float64)

    def __len__(self) -> int:
        return len(self.residues)


def _to_float(text: str) -> Optional[float]:
    """把 PDB 的定宽数字字段解析为 float; 失败返回 ``None``。"""
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def read_pdb(path: Union[str, Path], include_hetatm: bool = False) -> Structure:
    """解析 PDB 文件中的 ``ATOM`` 记录 (可选 ``HETATM``)。

    Parameters
    ----------
    path:
        PDB 文件路径。
    include_hetatm:
        是否同时解析 ``HETATM`` 记录 (如水分子、配体、修饰残基)。
        默认 ``False``, 即只保留标准 ``ATOM`` 记录。

    Returns
    -------
    Structure
        按文件中出现顺序组织好的残基列表, ``source`` 为文件名字符串。

    Notes
    -----
    * 解析严格按 PDB 定宽列位置切片完成, 不使用 ``str.split()``。
    * 空行、非 ``ATOM``/``HETATM`` 行、长度不足 66 列的行、坐标或残基号无法
      解析的行都会被**静默跳过**, 不抛异常; 这样即使遇到截断文件也能尽量
      读出可用部分。
    * 同一个 ``(chain, resseq, icode)`` 在文件中重复出现时 (例如 altLoc),
      其原子会被合并进同一个 :class:`Residue`; 同一原子名重复出现时后出现
      的坐标覆盖先出现的。
    * 每个原子记录的 B-factor 存进 ``Residue.bfactor``, 对 AlphaFold 输出
      而言这就是 per-atom 的 pLDDT。
    """
    path = Path(path)
    residues: List[Residue] = []
    index: Dict[Tuple[str, int, str], Residue] = {}

    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if len(line) < _MIN_LINE_LEN:
                # 空行、过短的行、以及任何不含完整 B-factor 列的行都跳过。
                continue
            record = line[_COL_RECORD].strip()
            if record == "ATOM":
                pass
            elif record == "HETATM" and include_hetatm:
                pass
            else:
                continue

            resseq = _to_float(line[_COL_RES_SEQ])
            if resseq is None:
                continue
            x = _to_float(line[_COL_X])
            y = _to_float(line[_COL_Y])
            z = _to_float(line[_COL_Z])
            if x is None or y is None or z is None:
                continue

            chain = line[_COL_CHAIN].strip() or " "
            icode = line[_COL_I_CODE].strip() or " "
            resname = line[_COL_RES_NAME].strip()
            key = (chain, int(round(resseq)), icode)

            residue = index.get(key)
            if residue is None:
                residue = Residue(
                    chain=chain,
                    resseq=int(round(resseq)),
                    icode=icode,
                    resname=resname,
                )
                index[key] = residue
                residues.append(residue)
            elif resname and not residue.resname:
                residue.resname = resname

            atom_name = line[_COL_ATOM_NAME].strip()
            residue.atoms[atom_name] = np.asarray([x, y, z], dtype=np.float64)
            bfactor = _to_float(line[_COL_BFACTOR])
            residue.bfactor[atom_name] = 0.0 if bfactor is None else float(bfactor)

    return Structure(residues=residues, source=path.name)


def _format_atom_name(atom_name: str) -> str:
    """按 PDB 惯例把原子名排版进 4 列宽。

    真实 PDB 文件里单字符元素的原子名是从**第 14 列**开始的, 也就是第 13 列
    留一个空格::

        ATOM      1  N   MET A   1      ...     <- " N  " (N 在第 14 列)
        ATOM      2  CA  MET A   1      ...     <- " CA " (CA 从第 14 列开始)

    因此对长度小于 4 的名字要写成 ``(" " + name).ljust(4)``, 而**不是**
    ``name.rjust(4)`` —— 后者会得到 ``"  CA"``, 把原子名整体右移一列,
    使按列读取的第三方解析器 (以及 PDB 校验工具) 判定错位。

    长度恰好为 4 的名字 (如 ``HG11``) 原样输出; 空名字回退为 ``"X"``,
    以免写出一行完全无法反解的记录。

    注: 双字符元素 (FE / ZN / MG) 严格说应左对齐 (``"FE  "``), 本函数会写成
    ``" FE "``。这类原子绝大多数属于 HETATM, 而本模块只写 ATOM 记录,
    所以不影响本项目的数据通路。
    """
    name = atom_name.strip()[:4]
    if not name:
        name = "X"
    if len(name) >= 4:
        return name
    return (" " + name).ljust(4)


def _format_res_name(resname: str) -> str:
    """残基名占 3 列, 左对齐 (如 ``"ALA"``); 超长时截断。"""
    name = resname.strip()[:3]
    return name.ljust(3)


def write_pdb(structure: Structure, path: Union[str, Path]) -> None:
    """把 :class:`Structure` 写成合法 PDB 文件 (定宽排版)。

    Parameters
    ----------
    structure:
        待写出的结构。
    path:
        输出路径; 父目录不存在时会被自动创建。

    Notes
    -----
    * 只写 ``ATOM`` 记录, 末尾写 ``TER`` 与 ``END``。
    * 残基序号**按出现顺序从 1 开始重排**, 插入码统一写空格; 因此写出再读回
      时 ``key`` 可能与原始文件不同 (但残基顺序、名称、坐标、B-factor 保持一致)。
    * 占据率 (occupancy) 固定写 1.00。
    * B-factor 列写**该原子自己的 B-factor** (只有该原子没有 B-factor 记录时
      才回退到 :attr:`Residue.mean_bfactor`), 格式 ``%6.2f``。因此往返
      (round-trip) 时坐标精确到 3 位小数、B-factor 精确到 2 位小数。
    * 原子名按 PDB 惯例排版: 名字不足 4 列时前补一个空格再右填充
      (``N`` -> ``" N  "``, ``CA`` -> ``" CA "``), 使单字符元素落在第 14 列,
      便于其它解析器按列读取。
    """
    path = Path(path)
    parent = path.parent
    if str(parent) not in ("", "."):
        os.makedirs(parent, exist_ok=True)

    lines: List[str] = []
    serial = 0
    last_chain = " "
    for res_index, residue in enumerate(structure.residues, start=1):
        resseq = res_index
        # 残基序号超过 9999 时 PDB 会溢出列宽 (真正的 PDB 用 hy36 编码);
        # 这里退化为 "****" 之外的行为只能是让字段变宽, 因此显式夹住。
        if resseq > 9999:
            resseq = 9999
        for atom_name in sorted(residue.atoms.keys()):
            serial += 1
            xyz = np.asarray(residue.atoms[atom_name], dtype=np.float64).reshape(3)
            bfactor = float(residue.bfactor.get(atom_name, residue.mean_bfactor))
            lines.append(
                # 拼接后的列布局 (与 read_pdb 的切片一一对应):
                #   [0:6] 记录名 (左对齐)   [6:11] 序号 (右对齐)
                #   [11:12] 空格           [12:16] 原子名            [16:17] altLoc 空格
                #   [17:20] 残基名         [20:21] 空格              [21:22] 链 ID
                #   [22:26] 残基号 (右对齐) [26:27] 插入码  [27:30] 三个空格
                #   [30:38] x   [38:46] y   [46:54] z   (各 %8.3f)
                #   [54:60] occupancy (6.2f)   [60:66] B-factor (6.2f)
                #   [66:76] 十个空格作为分隔   [76:78] 元素符号 (右对齐)
                # 注意: 残基名与链 ID 之间**只能有一个**空格 (列 21)。
                # 这里若写成两个空格, 链 ID 会落到列 22, 其后所有字段右移一列,
                # read_pdb 就会把链 ID 当成残基号的一部分而解析失败。
                "ATOM  {serial:>5d} {atom_name:4s}{altloc:1s}"
                "{res_name:3s}{gap:1s}{chain:1s}"
                "{resseq:>4d}{icode:1s}{gap3:3s}"
                "{x:8.3f}{y:8.3f}{z:8.3f}"
                "{occ:6.2f}{bfac:6.2f}"
                "{gap10:10s}{element:>2s}".format(
                    serial=serial % 100000,
                    atom_name=_format_atom_name(atom_name),
                    altloc=" ",
                    res_name=_format_res_name(residue.resname),
                    gap=" ",
                    chain=(residue.chain or " ")[:1],
                    resseq=resseq,
                    icode=" ",
                    gap3="   ",
                    x=float(xyz[0]),
                    y=float(xyz[1]),
                    z=float(xyz[2]),
                    occ=1.0,
                    bfac=bfactor,
                    gap10=" " * 10,
                    element=atom_name.strip()[:1].rjust(2),
                )
            )
        last_chain = (residue.chain or " ")[:1]
        lines.append("TER   {serial:>5d}      {res_name:3s} {chain:1s}{resseq:>4d}".format(
            serial=(serial + 1) % 100000,
            res_name=_format_res_name(residue.resname),
            chain=last_chain,
            resseq=resseq,
        ))
    lines.append("END")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def align_residues(
    a: Structure,
    b: Structure,
    chain_a: Optional[str] = None,
    chain_b: Optional[str] = None,
) -> Tuple[List[Residue], List[Residue]]:
    """按残基身份键求交集, 返回可以一一对应的残基配对。

    Parameters
    ----------
    a, b:
        两个结构 (通常 ``a`` 是预测结构, ``b`` 是参考结构)。
    chain_a, chain_b:
        可选的链过滤; 给出时先在各自结构上取对应链, 再求交集。
        ``chain_a`` 只作用于 ``a``, ``chain_b`` 只作用于 ``b``。

    Returns
    -------
    (list_a, list_b)
        两个等长列表, ``list_a[i]`` 与 ``list_b[i]`` 是同一个残基身份
        ``(chain, resseq, icode)``, 且两边都含有 CA 原子。
        顺序**完全跟随 ``a`` 的出现顺序**。

    Notes
    -----
    比较键是 ``(chain, resseq, icode)``, 也就是说两条结构的链 ID 与残基
    编号必须一致才能配对。AlphaFold 输出与实验结构经常在链 ID 或编号起点
    上不一致, 此时应先用 ``--chain-pred/--chain-ref`` 选链, 或先把参考
    结构重新编号。
    """
    struct_a = a.chain(chain_a) if chain_a is not None else a
    struct_b = b.chain(chain_b) if chain_b is not None else b

    index_b: Dict[Tuple[str, int, str], Residue] = {}
    for res in struct_b.ca_residues():
        # 若 b 中同一 key 重复出现, 保留先出现的那个, 保证配对确定性。
        index_b.setdefault(res.key, res)

    list_a: List[Residue] = []
    list_b: List[Residue] = []
    for res in struct_a.ca_residues():
        partner = index_b.get(res.key)
        if partner is None:
            continue
        list_a.append(res)
        list_b.append(partner)
    return list_a, list_b


# ---------------------------------------------------------------------------
# DBREF: 把 PDB 的本地残基编号映射到数据库 (UniProt) 编号
# ---------------------------------------------------------------------------

@dataclass
class DbRef:
    """一条 ``DBREF`` 记录: PDB 链的编号区间到数据库编号区间的映射。

    Attributes
    ----------
    chain:
        PDB 链 ID。
    pdb_start, pdb_end:
        该链在 PDB 文件里使用的残基编号区间。
    database:
        数据库名, 通常是 ``"UNP"`` (UniProt)。
    accession:
        数据库登录号 (如 ``"P00533"``)。
    db_start, db_end:
        对应的数据库编号区间。
    """

    chain: str
    pdb_start: int
    pdb_end: int
    database: str
    accession: str
    db_start: int
    db_end: int

    @property
    def offset(self) -> int:
        """数据库编号 减去 PDB 编号。"""
        return self.db_start - self.pdb_start


def read_dbref(path: Union[str, Path]) -> List[DbRef]:
    """解析 PDB 文件里的 ``DBREF`` 记录。

    ``DBREF`` 给出"该链的本地残基编号"与"数据库编号"之间的对应区间。
    对结构预测评估而言这一点至关重要:

    实验结构 (如 ``1M17``) 常常使用**构建体自身的编号**, 而 AlphaFold 输出
    使用 **UniProt 全长编号**。两者若按 ``(chain, resseq)`` 直接匹配, 会得到
    一段**数量级看起来很正常、实际完全错误**的对应关系 —— 例如 1M17 的
    残基 671 其实是 UniProt 的 695, 直接匹配会把 671 对到 671 上, 整整错开
    24 个残基, 于是 RMSD 变成二十多埃、TM-score 掉到 0.12, 而这些数字看上去
    又"像是"一个低质量模型的正常评估结果, 极具误导性。

    Returns
    -------
    list of DbRef
        文件中出现的全部 DBREF 记录 (按文件顺序); 没有则返回空列表。
    """
    references: List[DbRef] = []
    with open(Path(path), "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if len(line) < 67 or line[0:6].strip() != "DBREF":
                continue
            pdb_start = _to_float(line[14:18])
            pdb_end = _to_float(line[20:24])
            db_start = _to_float(line[55:60])
            db_end = _to_float(line[62:67])
            if None in (pdb_start, pdb_end, db_start, db_end):
                continue
            references.append(
                DbRef(
                    chain=line[12:13].strip() or " ",
                    pdb_start=int(round(pdb_start)),
                    pdb_end=int(round(pdb_end)),
                    database=line[26:32].strip(),
                    accession=line[33:41].strip(),
                    db_start=int(round(db_start)),
                    db_end=int(round(db_end)),
                )
            )
    return references


def remap_to_database(
    structure: Structure,
    references: List[DbRef],
    accession: Optional[str] = None,
) -> Tuple[Structure, List[str]]:
    """按 ``DBREF`` 把结构的残基编号平移到数据库 (UniProt) 编号。

    Parameters
    ----------
    structure:
        待转换的结构 (通常是实验结构)。
    references:
        :func:`read_dbref` 的结果。
    accession:
        只采用该登录号的 DBREF; 为 ``None`` 时采用全部记录。

    Returns
    -------
    (structure, notes)
        编号已转换的**新** :class:`Structure` (不修改原对象), 以及若干条中文
        说明 (每个受影响的链一条), 便于调用方打印出来供人工核对。没有可用
        DBREF 时原样返回, 并在说明中讲清楚。
    """
    notes: List[str] = []
    wanted: Dict[str, DbRef] = {}
    for reference in references:
        if accession is not None and reference.accession != accession:
            continue
        # 同一条链有多条 DBREF 时保留最后一条, 并如实记录该情况。
        wanted[reference.chain] = reference

    if not wanted:
        notes.append(
            "没有可用的 DBREF 记录, 保持原有编号不变 (此时只能靠人工核对编号体系)"
        )
        return Structure(residues=list(structure.residues), source=structure.source), notes

    new_residues: List[Residue] = []
    for residue in structure.residues:
        reference = wanted.get(residue.chain)
        if reference is None:
            new_residues.append(residue)
            continue
        new_residues.append(
            Residue(
                chain=residue.chain,
                resseq=residue.resseq + reference.offset,
                icode=residue.icode,
                resname=residue.resname,
                atoms=dict(residue.atoms),
                bfactor=dict(residue.bfactor),
            )
        )

    for chain_id in sorted(wanted):
        reference = wanted[chain_id]
        notes.append(
            "链 {0}: PDB 编号 {1}-{2}  ->  {3} {4} 编号 {5}-{6}  (偏移 {7:+d})".format(
                chain_id,
                reference.pdb_start,
                reference.pdb_end,
                reference.database or "DB",
                reference.accession,
                reference.db_start,
                reference.db_end,
                reference.offset,
            )
        )
    return Structure(residues=new_residues, source=structure.source), notes
