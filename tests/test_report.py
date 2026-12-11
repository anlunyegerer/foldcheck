"""端到端流程测试: ``evaluate_pair`` / ``calibrate_pair`` / 报告渲染 / CLI。

这些测试使用**合成数据** (来自 :mod:`foldcheck.synthetic`), 因此完全离线、
确定性, 且不需要任何真实结构文件。测试只断言"接口契约与数值合理性"
(类型、可序列化性、单调方向、边界不崩), 不断言任何具体的实验数值。
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from foldcheck.cli import main  # noqa: E402
from foldcheck.pdb_io import read_pdb, write_pdb  # noqa: E402
from foldcheck.report import (  # noqa: E402
    calibrate_pair,
    evaluate_pair,
    format_report,
    load_json,
    save_json,
)
from foldcheck.synthetic import build_structure, make_synthetic_pair  # noqa: E402


class TestEvaluatePair(unittest.TestCase):
    """``evaluate_pair`` 的输出契约。"""

    def test_keys_and_types(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=80, seed=0)
        result = evaluate_pair(prediction, reference)
        expected_keys = {
            "n_residues", "rmsd", "tm_score", "gdt_ts", "gdt_ha", "lddt",
            "contact_f1", "error_threshold", "error_mean", "error_median",
            "plddt_mean", "ece", "mce", "brier", "nll", "auroc",
            "average_precision", "aurc", "reliability",
        }
        for key in expected_keys:
            self.assertIn(key, result, "缺少键: {0}".format(key))

        self.assertEqual(result["n_residues"], 80)
        self.assertIsInstance(result["reliability"], list)
        self.assertGreater(len(result["reliability"]), 0)
        for entry in result["reliability"]:
            self.assertIsInstance(entry, dict)
            for key in ("bin_lo", "bin_hi", "count", "mean_conf", "accuracy"):
                self.assertIn(key, entry)

        # 所有数值都是可 JSON 序列化的 Python 类型。
        for key, value in result.items():
            if key in ("reliability", "reason"):
                continue
            self.assertTrue(
                value is None or isinstance(value, (int, float, str)),
                "键 {0} 的类型是 {1}".format(key, type(value)),
            )

        # 自比对: 预测结构换成参考结构本身时应该是完美分数。
        perfect = evaluate_pair(reference, reference)
        self.assertAlmostEqual(perfect["rmsd"], 0.0, places=6)
        self.assertAlmostEqual(perfect["tm_score"], 1.0, places=6)
        self.assertAlmostEqual(perfect["gdt_ts"], 100.0, places=6)
        self.assertAlmostEqual(perfect["lddt"], 1.0, places=6)

    def test_json_serializable(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=40, seed=2)
        result = evaluate_pair(prediction, reference)
        text = json.dumps(result, ensure_ascii=False)
        self.assertIn("tm_score", text)
        self.assertNotIn("NaN", text)

    def test_chain_filter_and_no_overlap(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=40, seed=4)
        result = evaluate_pair(prediction, reference, chain_pred="A", chain_ref="A")
        self.assertEqual(result["n_residues"], 40)
        # 指定一个不存在的链 -> 没有可匹配残基, 但不崩。
        empty = evaluate_pair(prediction, reference, chain_pred="Z")
        self.assertEqual(empty["n_residues"], 0)
        self.assertIsNone(empty["rmsd"])
        self.assertIn("reason", empty)

    def test_small_residue_counts_do_not_crash(self) -> None:
        for n_residues in (1, 2, 4):
            prediction, reference = make_synthetic_pair(n_residues=n_residues, seed=8)
            result = evaluate_pair(prediction, reference)
            self.assertEqual(result["n_residues"], n_residues)
            # 不崩 + 可序列化就是通过标准; n < 3 时指标为 None。
            json.dumps(result, ensure_ascii=False)
            if n_residues < 3:
                self.assertIsNone(result["tm_score"])
                self.assertIsNone(result["lddt"])
                self.assertIn("reason", result)

    def test_identical_coordinates_no_nan(self) -> None:
        # 所有残基坐标完全相同: 退化构型, 但不应产生 nan 或异常。
        coords = np.zeros((6, 3), dtype=np.float64)
        structure = build_structure(coords, np.full(6, 80.0))
        result = evaluate_pair(structure, structure)
        self.assertEqual(result["n_residues"], 6)
        json.dumps(result, ensure_ascii=False)


class TestCalibratePair(unittest.TestCase):
    """``calibrate_pair`` 的 K 折与输出契约。"""

    def test_cross_validated_keys(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=100, seed=0)
        result = calibrate_pair(prediction, reference, n_folds=5)
        self.assertTrue(result["cross_validated"])
        self.assertEqual(result["n_folds"], 5)
        for key in (
            "ece_raw", "ece_temperature", "ece_isotonic",
            "brier_temperature", "brier_isotonic",
            "nll_temperature", "nll_isotonic", "temperature",
        ):
            self.assertIn(key, result)
        # 原始 ECE 与 evaluate_pair 的 ece 必须一致。
        self.assertAlmostEqual(result["ece"], result["ece_raw"], places=12)
        for key in (
            "ece_temperature", "ece_isotonic", "brier_temperature",
            "brier_isotonic", "nll_temperature", "nll_isotonic", "temperature",
        ):
            self.assertIsNotNone(result[key], "键 {0} 不应为 None".format(key))
            self.assertTrue(math.isfinite(float(result[key])))
        self.assertGreater(float(result["temperature"]), 0.0)

    def test_folds_are_clamped_to_residue_count(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=4, seed=1)
        result = calibrate_pair(prediction, reference, n_folds=5)
        self.assertEqual(result["n_folds"], 4)
        self.assertTrue(result["cross_validated"])

        tiny, tiny_reference = make_synthetic_pair(n_residues=1, seed=1)
        tiny_result = calibrate_pair(tiny, tiny_reference, n_folds=5)
        self.assertFalse(tiny_result["cross_validated"])
        self.assertIsNone(tiny_result["ece_temperature"])
        self.assertIn("calibration_note", tiny_result)

    def test_deterministic(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=60, seed=5)
        first = calibrate_pair(prediction, reference, n_folds=5)
        second = calibrate_pair(prediction, reference, n_folds=5)
        self.assertEqual(first["ece_temperature"], second["ece_temperature"])
        self.assertEqual(first["ece_isotonic"], second["ece_isotonic"])
        self.assertEqual(first["temperature"], second["temperature"])

    def test_fold_count_variations(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=50, seed=6)
        for folds in (2, 3, 5, 10):
            result = calibrate_pair(prediction, reference, n_folds=folds)
            self.assertEqual(result["n_folds"], folds)
            self.assertIsNotNone(result["ece_isotonic"])
            json.dumps(result, ensure_ascii=False)


class TestReportRendering(unittest.TestCase):
    """``format_report`` 与 JSON 读写。"""

    def test_report_contains_sections(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=70, seed=0)
        result = calibrate_pair(prediction, reference)
        text = format_report(result)
        self.assertIn("结构相似性指标", text)
        self.assertIn("置信度校准指标", text)
        self.assertIn("需由 calibrate_pair 给出", text)
        self.assertIn("RMSD", text)
        self.assertIn("lDDT", text)
        self.assertIn("ECE", text)
        # 报告里不应出现 nan / inf 字面量。
        self.assertNotIn("nan", text)
        self.assertNotIn("inf", text)

    def test_report_on_empty_result(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=5, seed=0)
        result = evaluate_pair(prediction, reference, chain_pred="Z")
        text = format_report(result)
        self.assertIn("结构相似性指标", text)
        # 指标缺失时显示为占位符, 而不是 "None"。
        self.assertNotIn("None", text)

    def test_save_and_load_json(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=30, seed=0)
        result = calibrate_pair(prediction, reference)
        handle, path_text = tempfile.mkstemp(suffix=".json")
        os.close(handle)
        path = Path(path_text)
        try:
            save_json(result, path)
            restored = load_json(path)
        finally:
            try:
                path.unlink()
            except OSError:
                pass
        self.assertEqual(restored["n_residues"], result["n_residues"])
        self.assertAlmostEqual(restored["tm_score"], result["tm_score"], places=12)
        self.assertEqual(len(restored["reliability"]), len(result["reliability"]))


class TestCli(unittest.TestCase):
    """``foldcheck`` 命令行入口 (通过 ``main(argv)`` 直接调用)。"""

    def test_no_command_shows_help(self) -> None:
        self.assertEqual(main([]), 1)

    def test_demo_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            outdir = Path(directory) / "demo_out"
            code = main([
                "demo",
                "--outdir", str(outdir),
                "--n-residues", "48",
                "--seed", "0",
                "--plot", str(Path(directory) / "reliability.png"),
            ])
            self.assertEqual(code, 0)
            self.assertTrue((outdir / "synthetic_pred.pdb").exists())
            self.assertTrue((outdir / "synthetic_ref.pdb").exists())
            self.assertTrue((outdir / "report.json").exists())

            # 写出的 PDB 必须能被读回来, 且残基数一致。
            restored = read_pdb(outdir / "synthetic_pred.pdb")
            self.assertEqual(len(restored), 48)
            report = load_json(outdir / "report.json")
            self.assertEqual(report["n_residues"], 48)

    def test_eval_and_calib_subcommands(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=36, seed=0)
        with tempfile.TemporaryDirectory() as directory:
            pred_path = Path(directory) / "pred.pdb"
            ref_path = Path(directory) / "ref.pdb"
            write_pdb(prediction, pred_path)
            write_pdb(reference, ref_path)

            json_path = Path(directory) / "eval.json"
            code = main(["eval", "--pred", str(pred_path), "--ref", str(ref_path),
                         "--json", str(json_path)])
            self.assertEqual(code, 0)
            self.assertTrue(json_path.exists())
            self.assertEqual(load_json(json_path)["n_residues"], 36)

            calib_json = Path(directory) / "calib.json"
            code = main(["calib", "--pred", str(pred_path), "--ref", str(ref_path),
                         "--folds", "3", "--bins", "5", "--threshold", "1.5",
                         "--json", str(calib_json)])
            self.assertEqual(code, 0)
            calib = load_json(calib_json)
            self.assertEqual(calib["n_folds"], 3)
            self.assertEqual(calib["n_bins"], 5)
            self.assertAlmostEqual(calib["error_threshold"], 1.5, places=12)

    def test_missing_file_returns_error_code(self) -> None:
        code = main(["eval", "--pred", "definitely_missing_file.pdb", "--ref", "also_missing.pdb"])
        self.assertEqual(code, 2)

    def test_no_residue_overlap_returns_three(self) -> None:
        prediction, reference = make_synthetic_pair(n_residues=10, seed=0)
        with tempfile.TemporaryDirectory() as directory:
            pred_path = Path(directory) / "pred.pdb"
            ref_path = Path(directory) / "ref.pdb"
            write_pdb(prediction, pred_path)
            write_pdb(reference, ref_path)
            code = main(["eval", "--pred", str(pred_path), "--ref", str(ref_path),
                         "--chain-pred", "Z"])
            self.assertEqual(code, 3)


if __name__ == "__main__":
    unittest.main()
