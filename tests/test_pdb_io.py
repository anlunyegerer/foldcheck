"""PDB 解析 / 写出的往返与列宽正确性测试。

这里最重要的一点是**列位置**: PDB 是定宽格式, 解析代码用的是切片而不是
``split()``, 所以测试夹具也必须是逐列构造的。本文件里的手写夹具在每一行
旁边都标注了列号, 并在 :func:`_assert_fixture_columns` 里用断言把关键字段
的列位置再验证一遍 —— 一旦有人改动夹具字符串导致偏移, 测试会立刻失败,
而不是静默地"验证"了一个错误的解析器。
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from foldcheck.pdb_io import (  # noqa: E402
    DbRef,
    Residue,
    Structure,
    align_residues,
    read_dbref,
    read_pdb,
    remap_to_database,
    write_pdb,
)

# ---------------------------------------------------------------------------
# 手写的、列位置严格正确的 PDB 片段。
#
# 逐列对照 (1-based 列号):
#       1234567890123456789012345678901234567890123456789012345678901234567890
#       ATOM      1  CA  GLY A   1       1.500   2.250  -3.125  1.00 87.40           C
#       ATOM      2  N   GLY A   1       0.500   1.000   0.000  1.00 80.10           N
#       ATOM      3  CA  ALA A   2       4.000   2.000   0.000  1.00 91.20           C
#       ATOM      4  CA  SER B   5A      7.000   8.000   9.000  1.00 62.50           C
#       HETATM    5  O   HOH A 101       1.000   1.000   1.000  1.00 50.00           O
#   列 1-6   : "ATOM  " / "HETATM"
#   列 7-11  : 序号, 右对齐 ("    1")
#   列 12    : 空格
#   列 13-16 : 原子名, 右对齐 ("  CA", "   N")
#   列 17    : 空格
#   列 18-20 : 残基名, 左对齐 ("GLY")
#   列 22    : 链 ID ("A")
#   列 23-26 : 残基号, 右对齐 ("   1")
#   列 27    : 插入码 ("A")
#   列 31-38 : x, 8.3f
#   列 39-46 : y, 8.3f
#   列 47-54 : z, 8.3f
#   列 55-60 : occupancy, 6.2f
#   列 61-66 : B-factor, 6.2f
#   列 77-78 : element, 右对齐
# ---------------------------------------------------------------------------
_FIXTURE_LINES = [
    "ATOM      1  CA  GLY A   1       1.500   2.250  -3.125  1.00 87.40           C",
    "ATOM      2  N   GLY A   1       0.500   1.000   0.000  1.00 80.10           N",
    "ATOM      3  CA  ALA A   2       4.000   2.000   0.000  1.00 91.20           C",
    "ATOM      4  CA  SER B   5A      7.000   8.000   9.000  1.00 62.50           C",
    "HETATM    5  O   HOH A 101       1.000   1.000   1.000  1.00 50.00           O",
    "",
    "REMARK   这是一行非 ATOM 记录, 必须被忽略",
    "ATOM      6  CA  TRP A   3  ",  # 短行 (< 66 列), 必须被忽略而不是抛异常
    "END",
]

_FIXTURE_TEXT = "\n".join(_FIXTURE_LINES) + "\n"


def _assert_fixture_columns(test_case: unittest.TestCase) -> None:
    """验证手写夹具的关键字段确实落在 PDB 规定列上。

    这是"测试夹具自身的正确性测试": 如果夹具的列位置错了, 那么无论解析器
    对错都会失败, 从而避免"用错误的夹具验证了错误的解析器"。
    """
    line = _FIXTURE_LINES[0]
    test_case.assertEqual(len(line), 78)
    test_case.assertEqual(line[0:6], "ATOM  ")
    test_case.assertEqual(line[6:11].strip(), "1")
    test_case.assertEqual(line[12:16].strip(), "CA")
    test_case.assertEqual(line[17:20].strip(), "GLY")
    test_case.assertEqual(line[21], "A")
    test_case.assertEqual(line[22:26].strip(), "1")
    test_case.assertEqual(line[26], " ")
    test_case.assertEqual(float(line[30:38]), 1.5)
    test_case.assertEqual(float(line[38:46]), 2.25)
    test_case.assertEqual(float(line[46:54]), -3.125)
    test_case.assertEqual(float(line[54:60]), 1.0)
    test_case.assertEqual(float(line[60:66]), 87.40)

    insertion_line = _FIXTURE_LINES[3]
    test_case.assertEqual(insertion_line[17:20].strip(), "SER")
    test_case.assertEqual(insertion_line[21], "B")
    test_case.assertEqual(insertion_line[22:26].strip(), "5")
    test_case.assertEqual(insertion_line[26], "A")
    test_case.assertEqual(insertion_line[12:16].strip(), "CA")

    hetatm_line = _FIXTURE_LINES[4]
    test_case.assertEqual(hetatm_line[0:6].strip(), "HETATM")
    test_case.assertEqual(hetatm_line[17:20].strip(), "HOH")
    test_case.assertEqual(hetatm_line[22:26].strip(), "101")

    # 短行必须真的短于 66 列 (否则这个用例就没有测到东西)。
    test_case.assertLess(len(_FIXTURE_LINES[7]), 66)
    test_case.assertEqual(_FIXTURE_LINES[5], "")
    test_case.assertTrue(_FIXTURE_LINES[6].startswith("REMARK"))


class TestFixtureColumns(unittest.TestCase):
    """先验证夹具本身, 再验证解析器。"""

    def test_fixture_columns_are_correct(self) -> None:
        _assert_fixture_columns(self)


class TestReadPdb(unittest.TestCase):
    """``read_pdb`` 的解析行为。"""

    def setUp(self) -> None:
        _assert_fixture_columns(self)
        handle, path_text = tempfile.mkstemp(suffix=".pdb")
        os.close(handle)
        self.path = Path(path_text)
        with open(self.path, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(_FIXTURE_TEXT)

    def tearDown(self) -> None:
        try:
            self.path.unlink()
        except OSError:
            pass

    def test_parses_columns_correctly(self) -> None:
        structure = read_pdb(self.path)
        # 默认忽略 HETATM, 短行与非 ATOM 行也跳过: 只剩 3 个残基。
        # 三个残基各自都有 CA 原子 (夹具 4 行 ATOM 里, 第 2 行是第 1 个残基的 N),
        # 因此 ca_residues() 同样是 3 —— 这也与下面 plddt() 的 3 个值一致。
        self.assertEqual(len(structure), 3)
        self.assertEqual(len(structure.ca_residues()), 3)

        by_key = {residue.key: residue for residue in structure.residues}
        self.assertEqual(set(by_key.keys()), {("A", 1, " "), ("A", 2, " "), ("B", 5, "A")})

        gly = by_key[("A", 1, " ")]
        self.assertEqual(gly.resname, "GLY")
        self.assertEqual(gly.chain, "A")
        self.assertEqual(gly.resseq, 1)
        self.assertEqual(gly.icode, " ")
        self.assertEqual(sorted(gly.atoms.keys()), ["CA", "N"])
        np.testing.assert_allclose(gly.atoms["CA"], [1.5, 2.25, -3.125], atol=1e-9)
        np.testing.assert_allclose(gly.atoms["N"], [0.5, 1.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(gly.bfactor["CA"], 87.40, places=6)
        self.assertAlmostEqual(gly.bfactor["N"], 80.10, places=6)
        # mean_bfactor = (87.40 + 80.10) / 2 = 83.75
        self.assertAlmostEqual(gly.mean_bfactor, 83.75, places=6)

        ala = by_key[("A", 2, " ")]
        self.assertEqual(ala.resname, "ALA")
        np.testing.assert_allclose(ala.ca, [4.0, 2.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(ala.bfactor["CA"], 91.20, places=6)

        ser = by_key[("B", 5, "A")]
        self.assertEqual(ser.resname, "SER")
        self.assertEqual(ser.icode, "A")
        np.testing.assert_allclose(ser.ca, [7.0, 8.0, 9.0], atol=1e-9)
        self.assertAlmostEqual(ser.bfactor["CA"], 62.50, places=6)

    def test_plddt_uses_ca_bfactor(self) -> None:
        structure = read_pdb(self.path)
        # 只有含 CA 的残基参与: (A,1," ") 的 87.40 与 (A,2," ") 的 91.20,
        # (B,5,"A") 也有 CA, 因此是三个值。
        np.testing.assert_allclose(structure.plddt(), [87.40, 91.20, 62.50], atol=1e-9)
        self.assertEqual(structure.chains(), ["A", "B"])

    def test_include_hetatm(self) -> None:
        default_structure = read_pdb(self.path)
        self.assertEqual(len(default_structure), 3)
        with_hetatm = read_pdb(self.path, include_hetatm=True)
        self.assertEqual(len(with_hetatm), 4)
        keys = {residue.key for residue in with_hetatm.residues}
        self.assertIn(("A", 101, " "), keys)
        water = [r for r in with_hetatm.residues if r.key == ("A", 101, " ")][0]
        self.assertEqual(water.resname, "HOH")
        # 水分子没有 CA, 因此不影响 ca_coords / plddt。
        self.assertEqual(len(with_hetatm.ca_residues()), 3)

    def test_short_lines_and_blank_lines_do_not_raise(self) -> None:
        # 夹具里已经有空行、REMARK 行和 20 列的短行; 能解析完就说明不抛异常。
        structure = read_pdb(self.path)
        self.assertGreater(len(structure), 0)

    def test_chain_filter(self) -> None:
        structure = read_pdb(self.path)
        chain_a = structure.chain("A")
        self.assertEqual(len(chain_a), 2)
        self.assertEqual(chain_a.chains(), ["A"])
        self.assertEqual(len(structure.chain("Z")), 0)


class TestWriteAndRoundTrip(unittest.TestCase):
    """``write_pdb`` 的列宽与往返一致性。"""

    def _make_structure(self) -> Structure:
        first = Residue(chain="A", resseq=7, icode=" ", resname="ALA")
        first.atoms["CA"] = np.asarray([1.5, 2.25, -3.125], dtype=np.float64)
        first.atoms["N"] = np.asarray([0.5, 1.0, 0.0], dtype=np.float64)
        first.bfactor["CA"] = 87.4
        first.bfactor["N"] = 80.1

        second = Residue(chain="A", resseq=8, icode=" ", resname="GLY")
        second.atoms["CA"] = np.asarray([-4.0, 5.5, 6.25], dtype=np.float64)
        second.bfactor["CA"] = 62.5
        return Structure(residues=[first, second], source="unit-test")

    def test_round_trip(self) -> None:
        structure = self._make_structure()
        handle, path_text = tempfile.mkstemp(suffix=".pdb")
        os.close(handle)
        path = Path(path_text)
        try:
            write_pdb(structure, path)
            restored = read_pdb(path)
        finally:
            try:
                path.unlink()
            except OSError:
                pass

        self.assertEqual(len(restored), 2)
        # 残基序号从 1 开始按出现顺序重排。
        self.assertEqual([r.resseq for r in restored.residues], [1, 2])
        self.assertEqual([r.resname for r in restored.residues], ["ALA", "GLY"])
        self.assertEqual([r.chain for r in restored.residues], ["A", "A"])

        np.testing.assert_allclose(
            restored.residues[0].atoms["CA"], [1.5, 2.25, -3.125], atol=1e-3
        )
        np.testing.assert_allclose(
            restored.residues[0].atoms["N"], [0.5, 1.0, 0.0], atol=1e-3
        )
        np.testing.assert_allclose(
            restored.residues[1].atoms["CA"], [-4.0, 5.5, 6.25], atol=1e-3
        )
        # write_pdb 逐原子写出 B-factor (只有该原子没有 B-factor 时才回退到
        # 残基均值), 因此往返后每个原子的 B-factor 都应回到原值。
        self.assertAlmostEqual(restored.residues[0].bfactor["CA"], 87.40, places=3)
        self.assertAlmostEqual(restored.residues[0].bfactor["N"], 80.10, places=3)
        self.assertAlmostEqual(restored.residues[1].bfactor["CA"], 62.50, places=3)
        # 残基均值也随之保持一致。
        self.assertAlmostEqual(restored.residues[0].mean_bfactor, 83.75, places=3)

        # 往返后 CA 坐标矩阵完全一致 (places=3)。
        np.testing.assert_allclose(
            restored.ca_coords(), structure.ca_coords(), atol=1e-3
        )
        # 残基身份键按写出时的重排结果一致。
        self.assertEqual(
            [r.key for r in restored.residues], [("A", 1, " "), ("A", 2, " ")]
        )

    def test_written_lines_have_correct_columns(self) -> None:
        structure = self._make_structure()
        handle, path_text = tempfile.mkstemp(suffix=".pdb")
        os.close(handle)
        path = Path(path_text)
        try:
            write_pdb(structure, path)
            with open(path, "r", encoding="utf-8") as stream:
                lines = [line.rstrip("\n") for line in stream]
        finally:
            try:
                path.unlink()
            except OSError:
                pass

        atom_lines = [line for line in lines if line.startswith("ATOM")]
        self.assertEqual(len(atom_lines), 3)
        for line in atom_lines:
            self.assertGreaterEqual(len(line), 66)
            self.assertEqual(line[0:6], "ATOM  ")
            self.assertEqual(line[21], "A")
        self.assertTrue(lines[-1].startswith("END"))

        first_line = atom_lines[0]
        # 原子名按 PDB 惯例右移一列: CA -> " CA "
        self.assertEqual(first_line[12:16], " CA ")
        self.assertEqual(first_line[17:20], "ALA")
        self.assertEqual(first_line[22:26].strip(), "1")
        self.assertAlmostEqual(float(first_line[30:38]), 1.5, places=3)
        self.assertAlmostEqual(float(first_line[38:46]), 2.25, places=3)
        self.assertAlmostEqual(float(first_line[46:54]), -3.125, places=3)
        self.assertAlmostEqual(float(first_line[60:66]), 87.4, places=2)


class TestAlignResidues(unittest.TestCase):
    """``align_residues`` 的交集与链过滤行为。"""

    def _structure(self, entries) -> Structure:
        residues = []
        for chain, resseq, icode, x in entries:
            residue = Residue(chain=chain, resseq=resseq, icode=icode, resname="GLY")
            residue.atoms["CA"] = np.asarray([float(x), 0.0, 0.0], dtype=np.float64)
            residue.bfactor["CA"] = 90.0
            residues.append(residue)
        return Structure(residues=residues)

    def test_intersection_keeps_order_of_a(self) -> None:
        a = self._structure([("A", 3, " ", 3.0), ("A", 1, " ", 1.0), ("A", 2, " ", 2.0)])
        b = self._structure([("A", 2, " ", 20.0), ("A", 3, " ", 30.0), ("A", 9, " ", 90.0)])
        pairs_a, pairs_b = align_residues(a, b)
        self.assertEqual([r.resseq for r in pairs_a], [3, 2])
        self.assertEqual([r.resseq for r in pairs_b], [3, 2])
        np.testing.assert_allclose(pairs_b[0].ca, [30.0, 0.0, 0.0])

    def test_chain_filter(self) -> None:
        a = self._structure([("A", 1, " ", 1.0), ("B", 1, " ", 2.0)])
        b = self._structure([("A", 1, " ", 10.0), ("B", 1, " ", 20.0)])
        pairs_a, pairs_b = align_residues(a, b, chain_a="A", chain_b="B")
        # 链过滤后 a 只剩 A 链, b 只剩 B 链, 交集为空。
        self.assertEqual(len(pairs_a), 0)
        self.assertEqual(len(pairs_b), 0)

        pairs_a, pairs_b = align_residues(a, b, chain_a="A", chain_b="A")
        self.assertEqual(len(pairs_a), 1)
        np.testing.assert_allclose(pairs_a[0].ca, [1.0, 0.0, 0.0])
        np.testing.assert_allclose(pairs_b[0].ca, [10.0, 0.0, 0.0])

    def test_residues_without_ca_are_skipped(self) -> None:
        a = self._structure([("A", 1, " ", 1.0)])
        b = self._structure([("A", 1, " ", 10.0)])
        del b.residues[0].atoms["CA"]
        pairs_a, pairs_b = align_residues(a, b)
        self.assertEqual(len(pairs_a), 0)

    def test_insertion_code_matters(self) -> None:
        a = self._structure([("A", 5, "A", 1.0)])
        b = self._structure([("A", 5, " ", 10.0)])
        pairs_a, pairs_b = align_residues(a, b)
        self.assertEqual(len(pairs_a), 0)


class TestEmptyStructures(unittest.TestCase):
    """空结构不应导致异常。"""

    def test_empty_structure_accessors(self) -> None:
        empty = Structure()
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.chains(), [])
        self.assertEqual(empty.ca_residues(), [])
        self.assertEqual(empty.ca_coords().shape, (0, 3))
        self.assertEqual(empty.plddt().shape, (0,))
        self.assertEqual(len(empty.chain("A")), 0)

    def test_empty_residue_properties(self) -> None:
        residue = Residue(chain="A", resseq=1, icode=" ", resname="GLY")
        self.assertIsNone(residue.ca)
        self.assertEqual(residue.mean_bfactor, 0.0)
        self.assertEqual(residue.key, ("A", 1, " "))


class TestDbRef(unittest.TestCase):
    """``DBREF`` 解析与编号换算。

    夹具直接取自真实文件 (PDB 1M17 链 A 的 DBREF 行), 其列位置在
    :meth:`test_fixture_columns` 里被**独立复核**一遍 —— 这样即使有人改坏了
    夹具字符串, 测试会立刻失败, 而不是静默地"验证"了错误的解析器。
    """

    # 列位置 (0-based 切片):
    #   [0:6]   "DBREF "        [7:11]  idCode      [12]    chainID
    #   [14:18] seqBegin        [20:24] seqEnd
    #   [26:32] database        [33:41] dbAccession [42:54] dbId
    #   [55:60] dbseqBegin      [62:67] dbseqEnd
    _DBREF_LINE = (
        "DBREF  1M17 A  671   998  UNP    P00533   EGFR_HUMAN     695   1022              "
    )

    def test_fixture_columns(self) -> None:
        line = self._DBREF_LINE
        self.assertGreaterEqual(len(line), 67)
        self.assertEqual(line[0:6].strip(), "DBREF")
        self.assertEqual(line[7:11].strip(), "1M17")
        self.assertEqual(line[12], "A")
        self.assertEqual(line[14:18].strip(), "671")
        self.assertEqual(line[20:24].strip(), "998")
        self.assertEqual(line[26:32].strip(), "UNP")
        self.assertEqual(line[33:41].strip(), "P00533")
        self.assertEqual(line[55:60].strip(), "695")
        self.assertEqual(line[62:67].strip(), "1022")

    def _write_fixture(self, text: str):
        handle, path_text = tempfile.mkstemp(suffix=".pdb")
        os.close(handle)
        path = Path(path_text)
        with open(path, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        return path

    def test_read_dbref(self) -> None:
        path = self._write_fixture(self._DBREF_LINE + "\n")
        try:
            references = read_dbref(path)
        finally:
            try:
                path.unlink()
            except OSError:
                pass
        self.assertEqual(len(references), 1)
        reference = references[0]
        self.assertEqual(reference.chain, "A")
        self.assertEqual((reference.pdb_start, reference.pdb_end), (671, 998))
        self.assertEqual(reference.database, "UNP")
        self.assertEqual(reference.accession, "P00533")
        self.assertEqual((reference.db_start, reference.db_end), (695, 1022))
        # 1M17 的 671 号残基其实是 UniProt 的 695 号, 偏移 +24。
        # 不换算就按编号硬匹配, 会整体错开 24 个残基。
        self.assertEqual(reference.offset, 24)

    def test_read_dbref_ignores_other_records(self) -> None:
        path = self._write_fixture(
            "HEADER    TEST\n"
            "ATOM      1  CA  GLY A   1       1.000   2.000   3.000  1.00 90.00           C\n"
            "END\n"
        )
        try:
            self.assertEqual(read_dbref(path), [])
        finally:
            try:
                path.unlink()
            except OSError:
                pass

    def _structure(self, resseqs) -> Structure:
        residues = []
        for resseq in resseqs:
            residue = Residue(chain="A", resseq=resseq, icode=" ", resname="GLY")
            residue.atoms["CA"] = np.asarray([float(resseq), 0.0, 0.0], dtype=np.float64)
            residue.bfactor["CA"] = 90.0
            residues.append(residue)
        return Structure(residues=residues)

    def test_remap_shifts_residue_numbers(self) -> None:
        structure = self._structure([671, 672, 700])
        reference = DbRef(
            chain="A", pdb_start=671, pdb_end=998,
            database="UNP", accession="P00533", db_start=695, db_end=1022,
        )
        remapped, notes = remap_to_database(structure, [reference], accession="P00533")

        self.assertEqual([r.resseq for r in remapped.residues], [695, 696, 724])
        self.assertEqual(len(notes), 1)
        self.assertIn("+24", notes[0])
        # 返回的是新对象, 原结构不能被就地修改。
        self.assertEqual([r.resseq for r in structure.residues], [671, 672, 700])
        # 坐标与 B-factor 必须原样保留。
        np.testing.assert_allclose(remapped.residues[0].ca, [671.0, 0.0, 0.0])
        self.assertAlmostEqual(remapped.residues[0].bfactor["CA"], 90.0)

    def test_remap_respects_accession_filter(self) -> None:
        structure = self._structure([5])
        reference = DbRef(
            chain="A", pdb_start=1, pdb_end=10,
            database="UNP", accession="Q99999", db_start=100, db_end=109,
        )
        remapped, notes = remap_to_database(structure, [reference], accession="P00533")
        self.assertEqual([r.resseq for r in remapped.residues], [5])
        self.assertTrue(any("没有可用" in note for note in notes))

    def test_remap_without_dbref_is_identity(self) -> None:
        structure = self._structure([7])
        remapped, notes = remap_to_database(structure, [])
        self.assertEqual([r.resseq for r in remapped.residues], [7])
        self.assertEqual(len(notes), 1)
        self.assertIn("DBREF", notes[0])


if __name__ == "__main__":
    unittest.main()
