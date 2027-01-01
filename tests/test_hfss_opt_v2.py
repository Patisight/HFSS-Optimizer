"""Comprehensive offline unit tests for HFSS-Optimizer v2.0 (including HF-01..HF-08 audit regressions)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hfss_opt import __version__
from hfss_opt.aedt_parser import inspect_aedt_file
from hfss_opt.algorithms import create_optimizer, list_algorithms, recommend_algorithm, validate_config
from hfss_opt.hfss_backend import (
    ComScriptBackend,
    CrossProcessLock,
    PyAEDTBackend,
    _extract_objective_from_csv,
    _format_aedt_version,
    is_pid_alive,
    prepare_project_copy,
    probe_environment,
    writeback_project,
)
from hfss_opt.runner import OptimizationManager
from hfss_opt.safe_expr import UnsafeExpressionError, check_constraint, resolve_variable_bounds, safe_eval
from hfss_opt.templates import TEMPLATES, eval_benchmark


class HFSSOptV2Tests(unittest.TestCase):
    def test_safe_expr_and_injection_blocked(self):
        self.assertAlmostEqual(safe_eval("2 * x + sqrt(9) - dB(0.1)", {"x": 3.5}), 2.0 * 3.5 + 3.0 - (-20.0), places=5)
        ok, viol = check_constraint("feed <= L * 0.4", {"feed": 4.0, "L": 12.0})
        self.assertTrue(ok)
        self.assertEqual(viol, 0.0)
        ok2, viol2 = check_constraint("feed <= L * 0.4", {"feed": 6.0, "L": 10.0})
        self.assertFalse(ok2)
        self.assertAlmostEqual(viol2, 2.0, places=5)
        for bad in ("__import__('os').system('echo hi')", "open('x')", "x.__class__", "2 ** 9999"):
            with self.assertRaises(UnsafeExpressionError):
                safe_eval(bad, {"x": 1.0})

    def test_formula_bounds_and_cycle_detection(self):
        vs = [
            {"name": "L_low", "bounds": [20.0, 30.0]},
            {"name": "L_high", "bounds": [10.0, "L_low * 0.8"]},
        ]
        res = resolve_variable_bounds(vs, {"L_low": 25.0, "L_high": 25.0})
        self.assertEqual(res["L_high"], (10.0, 20.0))
        cyclic = [
            {"name": "a", "bounds": [0.0, "b"]},
            {"name": "b", "bounds": [0.0, "a"]},
        ]
        with self.assertRaises(ValueError):
            resolve_variable_bounds(cyclic, {"a": 1.0, "b": 1.0})

    def test_aedt_parser_synthetic_project(self):
        sample = """$begin 'AnsoftProject'
\t$begin 'Desktop'
\t\tVersion(2024, 2)
\t$end 'Desktop'
\t$begin 'HFSSModel'
\t\tName='PatchDemo'
\t\t$begin 'Properties'
\t\t\tVariableProp('L_p', 'UD', '', '29.5mm')
\t\t\tVariableProp('W_p', 'UD', '', 'L_p * 1.2')
\t\t$end 'Properties'
\t\t$begin 'Boundaries'
\t\t\t$begin 'P1'
\t\t\t\tBoundType='Wave Port'
\t\t\t$end 'P1'
\t\t$end 'Boundaries'
\t\t$begin 'SolveSetups'
\t\t\t$begin 'Setup1'
\t\t\t\tSetupType='HfssDriven'
\t\t\t\t$begin 'Sweeps'
\t\t\t\t\t$begin 'Sweep1'
\t\t\t\t\t\tRangeStart='2GHz'
\t\t\t\t\t\tRangeEnd='6GHz'
\t\t\t\t\t$end 'Sweep1'
\t\t\t\t$end 'Sweeps'
\t\t\t$end 'Setup1'
\t\t$end 'SolveSetups'
\t$end 'HFSSModel'
$end 'AnsoftProject'
"""
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "demo.aedt"
            fp.write_text(sample, encoding="utf-8")
            res = inspect_aedt_file(fp)
            self.assertEqual(res["aedt_version"], "2024.2")
            self.assertEqual(res["design_count"], 1)
            d0 = res["designs"][0]
            self.assertEqual(d0["name"], "PatchDemo")
            self.assertEqual(len(d0["variables"]), 2)
            self.assertFalse(d0["variables"][0]["is_expression"])
            self.assertTrue(d0["variables"][1]["is_expression"])
            self.assertEqual(d0["setups"][0]["sweeps"][0]["name"], "Sweep1")
            self.assertEqual(d0["excitations"][0]["type"], "Wave Port")

    def test_version_formatting_and_com_script_builder(self):
        self.assertEqual(_format_aedt_version("231"), "2023.1")
        self.assertEqual(_format_aedt_version("v252"), "2025.2")
        env = probe_environment()
        self.assertIn("mock_benchmark", env["available_backends"])
        cb = ComScriptBackend({"project_path": "C:/tmp/a.aedt", "design_name": "HFSSDesign1", "setup_name": "Setup1", "sweep_name": "Sweep"})
        script = cb.build_ironpython_script(
            {"L_patch": 29.5}, [{"name": "S11", "formula": "dB(S(1,1))"}], {"L_patch": "mm"}, Path("C:/tmp/out")
        )
        self.assertIn("oDesign.Analyze(", script)
        self.assertIn("oProject.Save()", script)
        self.assertIn("ExportToFile(", script)
        self.assertIn("done_", script)

    def test_smart_selector_and_all_5_algorithms(self):
        self.assertEqual(len(list_algorithms()), 5)
        r1 = recommend_algorithm({"n_vars": 4, "n_objectives": 1, "coupled_vars": True})
        self.assertEqual(r1["recommended_id"], "cmaes")
        r3 = recommend_algorithm({"n_vars": 6, "n_objectives": 3, "preference": "uniform_pareto"})
        self.assertEqual(r3["recommended_id"], "moead")
        r4 = recommend_algorithm({"n_vars": 5, "n_objectives": 4})
        self.assertEqual(r4["recommended_id"], "moead")

        for aid in ("mopso", "nsga2", "moead", "cmaes", "de"):
            tpl = dict(TEMPLATES["single_obj_matching"] if aid in ("cmaes", "de") else TEMPLATES["patch_s11_gain"])
            tpl.update({"algorithm": aid, "population_size": 8, "n_generations": 4, "seed": 7})
            opt = create_optimizer(tpl)
            pareto = opt.optimize(lambda p, b=tpl["benchmark"], objs=tpl["objectives"]: eval_benchmark(b, p, objs))
            self.assertGreaterEqual(len(pareto), 1, f"{aid} returned empty pareto")
            self.assertTrue(opt.pick_best_knee(pareto) is not None)

    def test_hf01_no_silent_mock_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = OptimizationManager(runs_dir=Path(td) / "runs")
            fake_aedt = Path(td) / "patch.aedt"
            fake_aedt.write_text("$begin 'AnsoftProject'\n$end 'AnsoftProject'\n", encoding="utf-8")
            with patch("hfss_opt.runner.probe_environment", return_value={
                "recommended_backend": "mock_benchmark",
                "available_backends": ["mock_benchmark"],
            }):
                # Existing project + unavailable HFSS must fail loudly.
                cfg = dict(TEMPLATES["patch_s11_gain"], backend="auto", hfss={"project_path": str(fake_aedt)})
                with self.assertRaises(RuntimeError):
                    mgr.start(cfg, wait=True)
                # Absent project must raise FileNotFoundError.
                cfg_absent = dict(TEMPLATES["patch_s11_gain"], backend="auto", hfss={"project_path": str(Path(td) / "missing.aedt")})
                with self.assertRaises(FileNotFoundError):
                    mgr.start(cfg_absent, wait=True)
            # Explicit mock run is clearly labeled as mock_simulation.
            cfg_mock = dict(TEMPLATES["patch_s11_gain"], backend="mock_benchmark", population_size=6, n_generations=2)
            st = mgr.start(cfg_mock, wait=True)
            self.assertEqual(st["data_source"], "mock_simulation")
            res = mgr.get_run_results(st["run_id"])
            self.assertIn("MOCK SIMULATION", res["report_md"])

    def test_hf02_copy_lock_and_writeback(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "orig.aedt"
            src.write_text("ORIGINAL_MODEL", encoding="utf-8")
            run_dir = Path(td) / "run_1"
            info = prepare_project_copy(src, run_dir, copy_project_for_run=True)
            self.assertTrue(info["copied"])
            work = Path(info["working_project_path"])
            self.assertNotEqual(work, src.resolve())
            work.write_text("MODIFIED_MODEL", encoding="utf-8")
            self.assertEqual(src.read_text(encoding="utf-8"), "ORIGINAL_MODEL")
            with self.assertRaises(ValueError):
                writeback_project(work, src, confirm=False)
            wb = writeback_project(work, src, confirm=True)
            self.assertTrue(Path(wb["backup"]).is_file())
            self.assertEqual(Path(wb["backup"]).read_text(encoding="utf-8"), "ORIGINAL_MODEL")
            self.assertEqual(src.read_text(encoding="utf-8"), "MODIFIED_MODEL")

            with patch.dict("os.environ", {"HFSS_OPT_HOME": td}):
                lk1 = CrossProcessLock("unit_test_lock_key", label="demo", run_id="r1")
                lk2 = CrossProcessLock("unit_test_lock_key", label="demo", run_id="r2")
                with lk1:
                    with self.assertRaises(RuntimeError):
                        lk2.acquire()

    def test_hf03_failed_solve_blocks_stale_data(self):
        fake = PyAEDTBackend({"setup_name": "Setup1"})
        fake.app = MagicMock()
        fake.app.analyze.return_value = False
        fake.app.save_project.return_value = False
        fake.app.odesign.GetModule.return_value.ExportToFile.side_effect = (
            lambda _, p: Path(p).write_text("Freq [GHz],value\n3.5,-18\n", encoding="utf-8")
        )
        with self.assertRaises(RuntimeError):
            fake.evaluate({"L_patch": 30.0}, [{"name": "S11", "formula": "dB(S(1,1))"}], {"L_patch": "mm"})

        # Far-field target without context must fail cleanly.
        fake2 = PyAEDTBackend({"setup_name": "Setup1"})
        fake2.app = MagicMock()
        fake2.app.analyze.return_value = True
        fake2.app.save_project.return_value = True
        with self.assertRaises(ValueError):
            fake2.evaluate({"L_patch": 30.0}, [{"name": "Gain_dBi", "formula": "Peak(Gain)"}], {"L_patch": "mm"})

    def test_hf04_csv_units_aggregation_and_empty_band(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "s11.csv"
            for unit, factor in [("GHz", 1), ("MHz", 1000), ("kHz", 1_000_000)]:
                f.write_text(
                    f"Freq [{unit}],S11\n" + "".join(f"{fr * factor},{v}\n" for fr, v in [(1, -22), (1.5, -3), (2, -18)]),
                    encoding="utf-8",
                )
                val = _extract_objective_from_csv(f, {"freq_range": [1, 2], "constraint": "max", "freq_unit": "GHz"})
                self.assertEqual(val, -3.0)
                with self.assertRaises(ValueError):
                    _extract_objective_from_csv(f, {"freq_range": [3, 4], "constraint": "max", "freq_unit": "GHz"})
                with self.assertRaises(ValueError):
                    _extract_objective_from_csv(f, {"freq_range": [1, 2], "freq_unit": "GHz"})
            # Multi-column ambiguity must fail instead of guessing last column.
            fm = Path(td) / "multi.csv"
            fm.write_text("Freq [GHz],S11,S21\n1,-12,-1\n2,-15,-2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                _extract_objective_from_csv(fm, {"name": "Other", "freq": 1.0, "freq_unit": "GHz"})
            self.assertEqual(_extract_objective_from_csv(fm, {"column": "S21", "freq": 1.0, "freq_unit": "GHz"}), -1.0)
            # Missing frequency unit header rejected.
            fu = Path(td) / "nounit.csv"
            fu.write_text("Freq,S11\n1,-10\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                _extract_objective_from_csv(fu, {"freq": 1.0, "freq_unit": "GHz"})

    def test_hf05_persistent_detached_worker_and_hf06_scoping(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = OptimizationManager(runs_dir=Path(td) / "runs")
            cfg = dict(TEMPLATES["patch_s11_gain"], backend="mock_benchmark", population_size=6, n_generations=3, hfss={"mock_sleep_sec": 0.02})
            st = mgr.start(cfg, wait=False, scope={"project_id": "projA", "owner_member": "alice", "share_with": []})
            rid = st["run_id"]
            # Fresh manager simulates a new MCP session reading persisted state.
            mgr2 = OptimizationManager(runs_dir=Path(td) / "runs")
            deadline = time.time() + 15.0
            cur = {}
            while time.time() < deadline:
                cur = mgr2.get_status(run_id=rid, scope={"project_id": "projA", "owner_member": "alice"})
                if cur.get("status") in ("completed", "failed", "stopped", "interrupted"):
                    break
                time.sleep(0.1)
            self.assertEqual(cur.get("status"), "completed", cur)
            # Wait briefly for detached worker process to release worker.log before tempdir cleanup.
            pid = cur.get("pid")
            end_w = time.time() + 5.0
            while isinstance(pid, int) and pid > 0 and is_pid_alive(pid) and time.time() < end_w:
                time.sleep(0.05)
            # Blind reviewer without share_with cannot access alice's run.
            blocked = mgr2.get_run_results(rid, scope={"project_id": "projA", "owner_member": "rev1", "room_type": "review"})
            self.assertFalse(blocked["ok"])
            self.assertEqual(blocked["status"], "forbidden")
            # Implicit latest lookup for bob returns no run.
            self.assertEqual(mgr2.list_runs(scope={"project_id": "projA", "owner_member": "bob"}), [])

    def test_hf07_hard_budget_and_hf08_validation(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = OptimizationManager(runs_dir=Path(td) / "runs")
            for aid in ("mopso", "nsga2", "moead", "de", "cmaes"):
                name = "single_obj_matching" if aid in ("de", "cmaes") else "patch_s11_gain"
                cfg = dict(TEMPLATES[name], algorithm=aid, backend="mock_benchmark", population_size=8, n_generations=2, max_evaluations=3, seed=7)
                st = mgr.start(cfg, wait=True)
                self.assertEqual(st["status"], "completed")
                self.assertGreater(st["current"], 0)
                self.assertLessEqual(st["current"], 3, f"{aid} exceeded budget: {st['current']}/3")

            base = dict(TEMPLATES["patch_s11_gain"])
            self.assertTrue(validate_config({"variables": [], "objectives": []}))
            self.assertTrue(validate_config({**base, "algorithm": "bogus_alg"}))
            self.assertTrue(validate_config({**base, "backend": "bogus_be"}))
            self.assertTrue(validate_config({**base, "max_evaluations": -5}))
            self.assertTrue(validate_config({**base, "population_size": 2}))
            self.assertTrue(validate_config({**base, "constraints": ["__import__('os').system('x')"]}))

    def test_runner_and_mcp_plugin_protocol(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = OptimizationManager(runs_dir=Path(td))
            cfg = dict(TEMPLATES["dual_band_stacked_patch"])
            cfg.update({"algorithm": "auto", "population_size": 8, "n_generations": 3})
            st = mgr.start(cfg, wait=True)
            self.assertEqual(st["status"], "completed")
            self.assertGreaterEqual(len(st["pareto"]), 1)
            res = mgr.get_run_results(st["run_id"])
            self.assertTrue(res["ok"])
            self.assertIn("Recommended Knee / Best Solution", res["report_md"])
            self.assertTrue((Path(res["result_dir"]) / "summary.csv").is_file())

        reqs = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "hfss_recommend_algorithm", "arguments": {"n_vars": 5, "n_objectives": 3}}}),
        ]) + "\n"
        proc = subprocess.run(
            [sys.executable, "-u", str(ROOT / "mcp_plugin.py")],
            input=reqs, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        msgs = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[0]["result"]["serverInfo"]["name"], "hfss-optimizer")
        self.assertEqual(msgs[0]["result"]["serverInfo"]["version"], __version__)
        tool_names = [t["name"] for t in msgs[1]["result"]["tools"]]
        self.assertIn("hfss_start_optimization", tool_names)
        self.assertEqual(len(tool_names), 10)
        rec_payload = json.loads(msgs[2]["result"]["content"][0]["text"])
        self.assertTrue(rec_payload["ok"])
        self.assertIn("recommended_id", rec_payload)

    def test_bilingual_docs_and_ui_switcher(self):
        for fn in ("README.md", "README.en.md", "CHANGELOG.md", "CHANGELOG.en.md", "CONTRIBUTING.md", "CONTRIBUTING.en.md", "RELEASE_NOTES.md"):
            self.assertTrue((ROOT / fn).is_file(), f"Missing bilingual doc: {fn}")
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="langBtn"', html)
        self.assertIn("hfss-opt-lang", html)


if __name__ == "__main__":
    unittest.main()
