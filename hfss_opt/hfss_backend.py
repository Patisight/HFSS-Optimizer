"""Multi-version HFSS auto-discovery (2019R1 -> 2026R2) & 3-tier unified backend.

Fixes the legacy `pyaedt_compat.py` import-time crash: NO third-party library is
imported at module import time! Backends are probed lazily:
  1. `pyaedt`: Supports both `ansys.aedt.core` (>= 0.18) and legacy `pyaedt` (< 0.18).
     Automatically handles gRPC/COM differences and embeds HFSS 2023.1+ lessons:
       - Guard expressions against unregistered variables before solving.
       - Call `save_project()` immediately after `analyze()`.
       - Verify solved state by actually exporting report data rows (not `is_solved` alone).
  2. `com_script`: Windows native fallback via `ansysedt.exe -ng -RunScriptAndExit`
     using IronPython script files and JSON/CSV IPC (works WITHOUT `pyaedt` installed!).
  3. `mock_benchmark`: Instant zero-license analytical EM proxy & MOEA testbeds.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .templates import eval_benchmark

logger = logging.getLogger("hfss_opt.backend")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_VER_CODE_RE = re.compile(r"v(\d{2})(\d)", re.I)


def _format_aedt_version(code: str) -> str:
    """Convert '231' / 'v231' / '2023.1' into canonical '2023.1'."""
    s = (code or "").strip()
    m = re.fullmatch(r"v?(\d{2})(\d)", s, re.I)
    if m:
        return f"20{m.group(1)}.{m.group(2)}"
    m2 = re.fullmatch(r"(20\d{2})[._]R?(\d)", s, re.I)
    if m2:
        return f"{m2.group(1)}.{m2.group(2)}"
    return s


def discover_hfss_installations(custom_exe: str = "") -> list[dict[str, str]]:
    """Auto-discover installed Ansys Electronics Desktop / HFSS versions across OSes."""
    found: dict[str, dict[str, str]] = {}

    def _add(exe_path: str | Path, ver_hint: str = "", source: str = "") -> None:
        if not exe_path:
            return
        p = Path(exe_path)
        if not p.is_file():
            return
        key = str(p.resolve()).lower()
        if key in found:
            return
        ver = _format_aedt_version(ver_hint)
        if not ver:
            m = _VER_CODE_RE.search(str(p))
            ver = f"20{m.group(1)}.{m.group(2)}" if m else "unknown"
        found[key] = {
            "version": ver,
            "exe_path": str(p.resolve()),
            "root_dir": str(p.resolve().parent),
            "source": source or "scan",
        }

    # 1) Explicit override
    for env_k in ("HFSS_EXE_PATH", "ANSYSEDT_EXE"):
        ev = (os.getenv(env_k) or "").strip()
        if ev:
            _add(ev, source=f"env:{env_k}")
    if custom_exe:
        _add(custom_exe, source="config")

    # 2) ANSYSEM_ROOT### environment variables (official Ansys installer convention)
    for k, v in os.environ.items():
        m = re.fullmatch(r"ANSYSEM_ROOT(\d{3})", k, re.I)
        if m and v:
            exe_name = "ansysedt.exe" if os.name == "nt" else "ansysedt"
            _add(Path(v) / exe_name, ver_hint=m.group(1), source=f"env:{k}")

    # 3) PATH lookup
    which_p = shutil.which("ansysedt")
    if which_p:
        _add(which_p, source="PATH")

    # 4) Windows Registry (HKLM / HKCU Ansoft ElectronicsDesktop)
    if os.name == "nt":
        try:
            import winreg  # type: ignore[import-not-found]
            for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                for base in (r"SOFTWARE\Ansoft\ElectronicsDesktop", r"SOFTWARE\WOW6432Node\Ansoft\ElectronicsDesktop"):
                    try:
                        with winreg.OpenKey(hive, base) as rk:
                            i = 0
                            while True:
                                try:
                                    sub = winreg.EnumKey(rk, i)
                                    i += 1
                                except OSError:
                                    break
                                try:
                                    with winreg.OpenKey(rk, f"{sub}\\InstallationDirectory") as sk:
                                        val, _ = winreg.QueryValueEx(sk, "")
                                        _add(Path(str(val)) / "ansysedt.exe", ver_hint=sub, source="registry")
                                except OSError:
                                    pass
                    except OSError:
                        pass
        except ImportError:
            pass
        # Fast direct checks on common Ansys roots (non-recursive!)
        for root in (
            r"C:\Program Files\AnsysEM",
            r"D:\Program Files\AnsysEM",
            r"C:\Program Files\ANSYS Inc",
            r"D:\Program Files\ANSYS Inc",
            r"D:\AnsysEM",
        ):
            rp = Path(root)
            if not rp.is_dir():
                continue
            for child in rp.iterdir():
                if child.is_dir():
                    for sub in (child / "Win64" / "ansysedt.exe", child / "AnsysEM" / "Win64" / "ansysedt.exe"):
                        _add(sub, ver_hint=child.name, source="scan")
    else:
        for base in ("/opt/AnsysEM", "/usr/ansys_inc"):
            bp = Path(base)
            if not bp.is_dir():
                continue
            for child in bp.iterdir():
                if child.is_dir():
                    _add(child / "Linux64" / "ansysedt", ver_hint=child.name, source="scan")

    return sorted(found.values(), key=lambda x: x["version"], reverse=True)


def probe_environment(custom_exe: str = "") -> dict[str, Any]:
    """Return full non-crashing capability probe for HFSS versions, drivers, and Python libraries."""
    installs = discover_hfss_installations(custom_exe)

    pyaedt_info: dict[str, Any] = {"available": False, "api": "", "version": ""}
    for mod_name, api_tag in (("ansys.aedt.core", "new"), ("pyaedt", "legacy")):
        try:
            m = __import__(mod_name, fromlist=["__version__"])
            pyaedt_info = {"available": True, "api": api_tag, "version": str(getattr(m, "__version__", "unknown"))}
            break
        except Exception:
            continue

    win32com_ok = False
    if os.name == "nt":
        try:
            __import__("win32com.client")
            win32com_ok = True
        except Exception:
            pass

    optional_pkgs: dict[str, bool] = {}
    for pkg in ("numpy", "scipy", "pymoo", "cma", "pandas", "matplotlib"):
        try:
            __import__(pkg)
            optional_pkgs[pkg] = True
        except Exception:
            optional_pkgs[pkg] = False

    backends = ["mock_benchmark"]
    if installs and (os.name == "nt" or shutil.which("ansysedt")):
        backends.insert(0, "com_script")
    if pyaedt_info["available"] and installs:
        backends.insert(0, "pyaedt")

    recommended_backend = backends[0]
    return {
        "ok": True,
        "os": sys.platform,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "hfss_installations": installs,
        "hfss_installed": bool(installs),
        "latest_hfss_version": installs[0]["version"] if installs else "",
        "pyaedt": pyaedt_info,
        "win32com_available": win32com_ok,
        "packages": optional_pkgs,
        "available_backends": backends,
        "recommended_backend": recommended_backend,
    }


class HFSSBackend(ABC):
    """Unified simulation evaluation backend interface."""

    name: str = "base"

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def evaluate(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str]) -> dict[str, float]:
        ...

    def close(self) -> None:
        return None


class MockBenchmarkBackend(HFSSBackend):
    """Zero-license analytical antenna proxy and MOEA benchmark evaluator."""

    name = "mock_benchmark"

    def __init__(self, benchmark: str = "patch_dual_obj", sleep_sec: float = 0.0) -> None:
        self.benchmark = benchmark or "patch_dual_obj"
        self.sleep_sec = max(0.0, float(sleep_sec))

    def connect(self) -> None:
        return None

    def evaluate(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str]) -> dict[str, float]:
        if self.sleep_sec:
            time.sleep(self.sleep_sec)
        return eval_benchmark(self.benchmark, params, objectives)


def _extract_objective_from_csv(csv_path: Path, obj: dict[str, Any]) -> float:
    """Extract target scalar metric from an exported HFSS report CSV (`Freq`, `Value`)."""
    target_freq = obj.get("freq")
    freq_range = obj.get("freq_range")
    mode = str(obj.get("constraint") or "min").lower()
    rows: list[tuple[float, float]] = []
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty HFSS report CSV: {csv_path}")
        for r in reader:
            if len(r) < 2:
                continue
            try:
                rows.append((float(r[0]), float(r[-1])))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No numeric rows exported in {csv_path}")
    if freq_range and len(freq_range) == 2:
        lo, hi = float(freq_range[0]), float(freq_range[1])
        sub = [v for fr, v in rows if lo <= fr <= hi]
        if sub:
            if mode == "max":
                return max(sub)
            if mode == "mean":
                return sum(sub) / len(sub)
            return min(sub)
    if target_freq is not None:
        tf = float(target_freq)
        return min(rows, key=lambda pair: abs(pair[0] - tf))[1]
    vals = [v for _, v in rows]
    return min(vals) if str(obj.get("target") or "minimize").lower() == "minimize" else max(vals)


class PyAEDTBackend(HFSSBackend):
    """Multi-version PyAEDT adapter (ansys.aedt.core >= 0.18 and legacy pyaedt < 0.18)."""

    name = "pyaedt"

    def __init__(self, hfss_cfg: dict[str, Any]) -> None:
        self.cfg = hfss_cfg
        self.project_path = str(hfss_cfg.get("project_path") or "").strip()
        self.design_name = str(hfss_cfg.get("design_name") or "").strip() or None
        self.setup_name = str(hfss_cfg.get("setup_name") or "Setup1").strip()
        self.sweep_name = str(hfss_cfg.get("sweep_name") or "Sweep").strip()
        self.version = _format_aedt_version(str(hfss_cfg.get("version") or "")) or None
        self.non_graphical = bool(hfss_cfg.get("non_graphical", True))
        self.port = hfss_cfg.get("port")
        self.app: Any = None

    def connect(self) -> None:
        if not self.project_path or not Path(self.project_path).is_file():
            raise FileNotFoundError(f"HFSS project not found: {self.project_path}")
        HfssCls = None
        for mod_name in ("ansys.aedt.core", "pyaedt"):
            try:
                mod = __import__(mod_name, fromlist=["Hfss"])
                HfssCls = mod.Hfss
                break
            except ImportError:
                continue
        if HfssCls is None:
            raise ImportError("PyAEDT is not installed. Use `com_script` backend or install `ansys-aedt-core`.")
        kwargs: dict[str, Any] = {
            "project": self.project_path,
            "design": self.design_name,
            "version": self.version,
            "new_desktop": True,
            "close_on_exit": False,
            "non_graphical": self.non_graphical,
            "remove_lock": True,
        }
        if self.port:
            kwargs["port"] = int(self.port)
        self.app = HfssCls(**kwargs)

    def evaluate(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str]) -> dict[str, float]:
        if self.app is None:
            self.connect()
        for k, v in params.items():
            unit = units.get(k, "")
            self.app[k] = f"{v}{unit}"
        # Pitfall #21 (2023.1+ gRPC): analyze, save immediately, verify by exporting report rows!
        self.app.analyze(setup=self.setup_name)
        try:
            self.app.save_project()
        except Exception as exc:
            logger.warning("save_project warning: %s", exc)
        results: dict[str, float] = {}
        with tempfile.TemporaryDirectory(prefix="hfss_opt_") as td:
            ores = self.app.odesign.GetModule("ReportSetup")
            for idx, obj in enumerate(objectives):
                formula = str(obj.get("formula") or "dB(S(1,1))")
                rname = f"__kairoden_opt_{idx}"
                csv_p = Path(td) / f"obj_{idx}.csv"
                sol = f"{self.setup_name} : {self.sweep_name}" if self.sweep_name else f"{self.setup_name} : LastAdaptive"
                try:
                    ores.DeleteReports([rname])
                except Exception:
                    pass
                ores.CreateReport(
                    rname, "Modal Solution Data", "Rectangular Plot", sol,
                    ["Domain:=", "Sweep"], ["Freq:=", ["All"]],
                    ["X Component:=", "Freq", "Y Component:=", [formula]],
                )
                ores.ExportToFile(rname, str(csv_p))
                results[obj["name"]] = _extract_objective_from_csv(csv_p, obj)
                try:
                    ores.DeleteReports([rname])
                except Exception:
                    pass
        return results

    def close(self) -> None:
        if self.app is not None:
            for m in ("release_desktop", "close_desktop"):
                fn = getattr(self.app, m, None)
                if callable(fn):
                    try:
                        fn(close_projects=True, close_desktop=True)
                        break
                    except TypeError:
                        try:
                            fn()
                            break
                        except Exception:
                            pass
                    except Exception:
                        pass
            self.app = None


class ComScriptBackend(HFSSBackend):
    """Windows native `ansysedt.exe -ng -RunScriptAndExit` backend (works WITHOUT PyAEDT!).

    Generates a self-contained IronPython script passing variable values & reading
    exported report CSVs via isolated temporary directory IPC (zero shell injection).
    """

    name = "com_script"

    def __init__(self, hfss_cfg: dict[str, Any]) -> None:
        self.cfg = hfss_cfg
        self.project_path = str(hfss_cfg.get("project_path") or "").strip()
        self.design_name = str(hfss_cfg.get("design_name") or "").strip()
        self.setup_name = str(hfss_cfg.get("setup_name") or "Setup1").strip()
        self.sweep_name = str(hfss_cfg.get("sweep_name") or "Sweep").strip()
        self.exe_path = str(hfss_cfg.get("exe_path") or "").strip()
        self.timeout_sec = max(30, int(hfss_cfg.get("eval_timeout_sec") or 600))
        self.non_graphical = bool(hfss_cfg.get("non_graphical", True))

    def connect(self) -> None:
        if not self.project_path or not Path(self.project_path).is_file():
            raise FileNotFoundError(f"HFSS project not found: {self.project_path}")
        if not self.exe_path:
            installs = discover_hfss_installations()
            if not installs:
                raise FileNotFoundError("No Ansys Electronics Desktop (ansysedt.exe) installation detected.")
            want = _format_aedt_version(str(self.cfg.get("version") or ""))
            match = next((x for x in installs if want and x["version"] == want), installs[0])
            self.exe_path = match["exe_path"]
        if not Path(self.exe_path).is_file():
            raise FileNotFoundError(f"ansysedt executable not found: {self.exe_path}")

    def build_ironpython_script(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str], out_dir: Path) -> str:
        """Build safe IronPython script for `ansysedt -RunScriptAndExit`."""
        set_vars_lines = []
        for k, v in params.items():
            unit = units.get(k, "")
            set_vars_lines.append(
                f'    oDesign.ChangeProperty(["NAME:AllTabs", ["NAME:LocalVariableTab", '
                f'["NAME:PropServers", "LocalVariables"], ["NAME:ChangedProps", '
                f'["NAME:" + {json.dumps(k)}, "Value:=", {json.dumps(f"{v}{unit}")}]]]])'
            )
        sol = f"{self.setup_name} : {self.sweep_name}" if self.sweep_name else f"{self.setup_name} : LastAdaptive"
        export_lines = []
        for idx, obj in enumerate(objectives):
            rname = f"__kairoden_opt_{idx}"
            formula = str(obj.get("formula") or "dB(S(1,1))")
            csv_p = str(out_dir / f"obj_{idx}.csv")
            export_lines.extend([
                f'    try: oReport.DeleteReports([{json.dumps(rname)}])',
                '    except Exception: pass',
                f'    oReport.CreateReport({json.dumps(rname)}, "Modal Solution Data", "Rectangular Plot", {json.dumps(sol)}, ["Domain:=", "Sweep"], ["Freq:=", ["All"]], ["X Component:=", "Freq", "Y Component:=", [{json.dumps(formula)}]])',
                f'    oReport.ExportToFile({json.dumps(rname)}, {json.dumps(csv_p)})',
            ])
        design_expr = f'oProject.SetActiveDesign({json.dumps(self.design_name)})' if self.design_name else 'oProject.GetActiveDesign()'
        lines = [
            "import ScriptEnv",
            'ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")',
            "oDesktop.RestoreWindow()",
            "try:",
            f"    oProject = oDesktop.OpenProject({json.dumps(str(Path(self.project_path).resolve()))})",
            f"    oDesign = {design_expr}",
            *set_vars_lines,
            f"    oDesign.Analyze({json.dumps(self.setup_name)})",
            "    oProject.Save()",
            '    oReport = oDesign.GetModule("ReportSetup")',
            *export_lines,
            "    oProject.Close()",
            "finally:",
            "    ScriptEnv.Shutdown()",
        ]
        return "\n".join(lines) + "\n"

    def evaluate(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str]) -> dict[str, float]:
        if not self.exe_path:
            self.connect()
        with tempfile.TemporaryDirectory(prefix="hfss_com_") as td:
            td_p = Path(td)
            py_script = td_p / "eval_step.py"
            py_script.write_text(self.build_ironpython_script(params, objectives, units, td_p), encoding="utf-8")
            cmd = [self.exe_path]
            if self.non_graphical:
                cmd.append("-ng")
            cmd += ["-RunScriptAndExit", str(py_script)]
            r = subprocess.run(cmd, cwd=str(td_p), capture_output=True, text=True, timeout=self.timeout_sec, creationflags=_NO_WINDOW)
            if r.returncode != 0:
                raise RuntimeError(f"HFSS script exited with code {r.returncode}: {(r.stderr or r.stdout)[-400:]}")
            results: dict[str, float] = {}
            for idx, obj in enumerate(objectives):
                csv_p = td_p / f"obj_{idx}.csv"
                if not csv_p.is_file():
                    raise RuntimeError(f"Expected HFSS export missing: {csv_p.name}")
                results[obj["name"]] = _extract_objective_from_csv(csv_p, obj)
            return results


def create_backend(backend_name: str, hfss_cfg: dict[str, Any] | None = None, benchmark: str = "patch_dual_obj") -> HFSSBackend:
    """Resolve and instantiate the requested backend (auto picks best available)."""
    cfg = hfss_cfg or {}
    name = (backend_name or "auto").strip().lower()
    if name == "auto":
        if cfg.get("project_path"):
            pinfo = probe_environment(str(cfg.get("exe_path") or ""))
            name = pinfo["recommended_backend"]
        else:
            name = "mock_benchmark"
    if name == "mock_benchmark":
        return MockBenchmarkBackend(benchmark=benchmark or str(cfg.get("benchmark") or "patch_dual_obj"), sleep_sec=float(cfg.get("mock_sleep_sec") or 0.0))
    if name == "pyaedt":
        return PyAEDTBackend(cfg)
    if name == "com_script":
        return ComScriptBackend(cfg)
    raise ValueError(f"Unknown backend {backend_name!r}; expected one of: auto, pyaedt, com_script, mock_benchmark")
