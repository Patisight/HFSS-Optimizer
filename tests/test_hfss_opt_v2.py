"""Comprehensive offline unit tests for HFSS-Optimizer v2.0."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hfss_opt.aedt_parser import inspect_aedt_file
from hfss_opt.algorithms import create_optimizer, list_algorithms, recommend_algorithm, validate_config
from hfss_opt.hfss_backend import ComScriptBackend, _format_aedt_version, probe_environment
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

    def test_smart_selector_and_all_5_algorithms(self):
        self.assertEqual(len(list_algorithms()), 5)
        r1 = recommend_algorithm({"n_vars": 4, "n_objectives": 1, "coupled_vars": True})
        self.assertEqual(r1["recommended_id"], "cmaes")
        r3 = recommend_algorithm({"n_vars": 6, "n_objectives": 3, "preference": "uniform_pareto"})
        self.assertEqual(r3["recommended_id"], "moead")
        r4 = recommend_algorithm({"n_vars": 5, "n_objectives": 4})
        self.assertEqual(r4["recommended_id"], "moead")

        # Validate config catches bad inputs
        self.assertTrue(validate_config({"variables": [], "objectives": []}))

        # Run every built-in algorithm on fast synthetic benchmark
        for aid in ("mopso", "nsga2", "moead", "cmaes", "de"):
            tpl = dict(TEMPLATES["single_obj_matching"] if aid in ("cmaes", "de") else TEMPLATES["patch_s11_gain"])
            tpl.update({"algorithm": aid, "population_size": 8, "n_generations": 4, "seed": 7})
            opt = create_optimizer(tpl)
            pareto = opt.optimize(lambda p, b=tpl["benchmark"], objs=tpl["objectives"]: eval_benchmark(b, p, objs))
            self.assertGreaterEqual(len(pareto), 1, f"{aid} returned empty pareto")
            self.assertTrue(opt.pick_best_knee(pareto) is not None)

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

        # Stdio MCP handshake + tools/list + hfss_probe_env + hfss_recommend_algorithm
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
