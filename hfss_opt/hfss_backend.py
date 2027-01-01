"""Multi-version HFSS auto-discovery (2019R1 -> 2026R2) & hardened 3-tier backend.

Design guarantees (v2.0.0-beta.4):
  - Zero third-party imports at module import time (lazy backend loading).
  - NO silent fallback to `mock_benchmark` when `hfss.project_path` is specified.
  - Original `.aedt` files are treated as read-only by default: each run copies
    the project (and optional `.aedtresults` sibling) into an isolated run dir,
    records the source SHA-256, and sets `remove_lock=False` for PyAEDT.
  - Cross-process lock files under `<HFSS_OPT_HOME>/locks/` serialize real solves
    and prevent concurrent modification of the same project path.
  - Strict solve verification: failed `analyze()` or `save_project()`, missing
    or stale exported CSVs, ambiguous columns, missing frequency unit headers,
    empty frequency bands, or missing aggregation modes all fail loudly.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .templates import eval_benchmark

logger = logging.getLogger("hfss_opt.backend")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_VER_CODE_RE = re.compile(r"v(\d{2})(\d)", re.I)
_FREQ_UNIT_SCALE = {
    "hz": 1.0,
    "khz": 1e3,
    "mhz": 1e6,
    "ghz": 1e9,
    "thz": 1e12,
}
_FAR_FIELD_KEYWORDS = ("gain", "directiv", "efficien", "eirp", "rcp", "lcp", "realizedgain")


def resolve_data_home() -> Path:
    """Return persistent data root separated from Git code (respects `HFSS_OPT_HOME`)."""
    env_home = (os.getenv("HFSS_OPT_HOME") or "").strip()
    if env_home:
        base = Path(env_home).expanduser().resolve()
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "HFSS-Optimizer"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "HFSS-Optimizer"
    else:
        xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
        base = (Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")) / "hfss-optimizer"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_path_key(path: str | Path) -> str:
    p = str(Path(path).resolve())
    return p.lower() if os.name == "nt" else p


def is_pid_alive(pid: int | None) -> bool:
    """Best-effort cross-platform PID liveness probe."""
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class CrossProcessLock:
    """Atomic cross-process file lock under `<HFSS_OPT_HOME>/locks/` (never steals active/unknown locks)."""

    def __init__(self, key: str, label: str = "", run_id: str = "", timeout_sec: float = 0.0) -> None:
        self.key = key
        self.label = label or key
        self.run_id = run_id
        self.timeout_sec = max(0.0, float(timeout_sec))
        locks_dir = resolve_data_home() / "locks"
        locks_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        self.lock_path = locks_dir / f"{digest}.lock"
        self._acquired = False
        self._token = uuid.uuid4().hex

    def acquire(self) -> None:
        deadline = time.monotonic() + self.timeout_sec
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    payload = {
                        "token": self._token,
                        "pid": os.getpid(),
                        "run_id": self.run_id,
                        "label": self.label,
                        "acquired_at": datetime.now(timezone.utc).isoformat(),
                    }
                    os.write(fd, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                finally:
                    os.close(fd)
                self._acquired = True
                return
            except FileExistsError:
                info = ""
                try:
                    meta = json.loads(self.lock_path.read_text(encoding="utf-8"))
                    pid = meta.get("pid")
                    rid = meta.get("run_id") or "unknown"
                    alive_tag = "alive" if isinstance(pid, int) and is_pid_alive(pid) else "unknown/stale"
                    info = f"pid={pid} ({alive_tag}), run_id={rid}"
                except Exception:
                    info = "unreadable lock metadata"
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"HFSS resource lock busy for {self.label!r} ({info}). "
                        f"Refusing to steal or remove lock file: {self.lock_path}"
                    )
                time.sleep(0.25)

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            meta = json.loads(self.lock_path.read_text(encoding="utf-8"))
            if meta.get("token") == self._token:
                self.lock_path.unlink(missing_ok=True)
        except Exception:
            pass
        self._acquired = False

    def __enter__(self) -> "CrossProcessLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def prepare_project_copy(
    source_path: str | Path,
    run_dir: Path | None,
    copy_project_for_run: bool = True,
    copy_results: bool = False,
) -> dict[str, Any]:
    """Copy source `.aedt` into an isolated run directory so the original stays read-only."""
    src = Path(source_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"HFSS project not found: {src}")
    src_sha = _sha256_file(src)
    if not copy_project_for_run:
        return {
            "source_project_path": str(src),
            "source_sha256": src_sha,
            "working_project_path": str(src),
            "copied": False,
        }
    if run_dir is None:
        work_root = Path(tempfile.mkdtemp(prefix="hfss_copy_"))
    else:
        work_root = run_dir / "project_copy"
        work_root.mkdir(parents=True, exist_ok=True)
    dst = work_root / src.name
    shutil.copy2(src, dst)
    if copy_results:
        res_src = src.with_name(f"{src.stem}.aedtresults")
        res_dst = dst.with_name(f"{dst.stem}.aedtresults")
        if res_src.is_dir() and not res_dst.exists():
            shutil.copytree(res_src, res_dst)
    return {
        "source_project_path": str(src),
        "source_sha256": src_sha,
        "working_project_path": str(dst.resolve()),
        "copied": True,
    }


def writeback_project(working_path: str | Path, source_path: str | Path, *, confirm: bool = False) -> dict[str, str]:
    """Explicit opt-in helper to copy an optimized working `.aedt` back over the original with a backup."""
    if not confirm:
        raise ValueError("writeback_project requires confirm=True to overwrite the original .aedt file.")
    work = Path(working_path).resolve()
    src = Path(source_path).resolve()
    if not work.is_file():
        raise FileNotFoundError(f"Working project not found: {work}")
    if not src.is_file():
        raise FileNotFoundError(f"Original project not found: {src}")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = src.with_name(f"{src.stem}.bak_{ts}{src.suffix}")
    with CrossProcessLock(_normalize_path_key(src), label=str(src)):
        shutil.copy2(src, backup)
        shutil.copy2(work, src)
    return {"source": str(src), "backup": str(backup), "written_from": str(work)}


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

    for env_k in ("HFSS_EXE_PATH", "ANSYSEDT_EXE"):
        ev = (os.getenv(env_k) or "").strip()
        if ev:
            _add(ev, source=f"env:{env_k}")
    if custom_exe:
        _add(custom_exe, source="config")

    for k, v in os.environ.items():
        m = re.fullmatch(r"ANSYSEM_ROOT(\d{3})", k, re.I)
        if m and v:
            exe_name = "ansysedt.exe" if os.name == "nt" else "ansysedt"
            _add(Path(v) / exe_name, ver_hint=m.group(1), source=f"env:{k}")

    which_p = shutil.which("ansysedt")
    if which_p:
        _add(which_p, source="PATH")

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


def _is_far_field_objective(obj: dict[str, Any]) -> bool:
    rt = str(obj.get("report_type") or "").strip().lower()
    if rt == "far fields":
        return True
    blob = f"{obj.get('formula') or ''} {obj.get('name') or ''}".lower()
    return any(k in blob for k in _FAR_FIELD_KEYWORDS)


def _parse_freq_unit(header_cell: str, fallback: str = "") -> str:
    m = re.search(r"\[(hz|khz|mhz|ghz|thz)\]", header_cell or "", re.I)
    if m:
        return m.group(1).lower()
    if fallback:
        fb = fallback.strip().lower()
        if fb in _FREQ_UNIT_SCALE:
            return fb
    raise ValueError(f"CSV frequency column header missing unit (expected e.g. 'Freq [GHz]' or 'Freq [MHz]'): {header_cell!r}")


def _select_value_column(header: list[str], obj: dict[str, Any]) -> int:
    if len(header) < 2:
        raise ValueError(f"HFSS CSV header has fewer than 2 columns: {header!r}")
    if len(header) == 2:
        return 1
    want_col = str(obj.get("column") or "").strip().lower()
    candidates = [want_col] if want_col else []
    for key in ("formula", "name"):
        val = str(obj.get(key) or "").strip().lower()
        if val:
            candidates.append(val)
    for cand in candidates:
        exact = [i for i in range(1, len(header)) if header[i].strip().lower() == cand]
        if len(exact) == 1:
            return exact[0]
        norm_c = re.sub(r"\s+", "", cand)
        partial = [i for i in range(1, len(header)) if norm_c and norm_c in re.sub(r"\s+", "", header[i].lower())]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            raise ValueError(f"Ambiguous CSV columns matching {cand!r}: {[header[i] for i in partial]}")
    raise ValueError(
        f"Multi-column HFSS CSV requires explicit `column` matching one of {header[1:]}; refusing to guess last column."
    )


def _extract_objective_from_csv(csv_path: Path, obj: dict[str, Any]) -> float:
    """Extract target scalar metric from an exported HFSS report CSV with strict unit & band checks."""
    target_freq = obj.get("freq")
    freq_range = obj.get("freq_range")
    raw_mode = obj.get("constraint")
    if raw_mode is None or str(raw_mode).strip() == "":
        raw_mode = obj.get("aggregation")
    if raw_mode is None or str(raw_mode).strip() == "":
        raw_mode = obj.get("agg")
    mode = str(raw_mode).strip().lower() if raw_mode is not None and str(raw_mode).strip() != "" else ""

    target_unit = str(obj.get("freq_unit") or "GHz").strip().lower()
    if target_unit not in _FREQ_UNIT_SCALE:
        raise ValueError(f"Unsupported objective freq_unit {obj.get('freq_unit')!r}; expected Hz/kHz/MHz/GHz/THz.")

    rows: list[tuple[float, float]] = []
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty HFSS report CSV: {csv_path}")
        csv_unit = _parse_freq_unit(header[0], fallback=str(obj.get("assume_freq_unit") or ""))
        val_idx = _select_value_column(header, obj)
        scale = _FREQ_UNIT_SCALE[csv_unit] / _FREQ_UNIT_SCALE[target_unit]
        for r in reader:
            if len(r) <= val_idx:
                continue
            try:
                fr = float(r[0]) * scale
                val = float(r[val_idx])
                rows.append((fr, val))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No numeric rows exported in {csv_path}")

    min_f = min(fr for fr, _ in rows)
    max_f = max(fr for fr, _ in rows)

    if freq_range is not None:
        if not isinstance(freq_range, (list, tuple)) or len(freq_range) != 2:
            raise ValueError(f"freq_range must be a [lo, hi] pair, got {freq_range!r}")
        lo, hi = float(freq_range[0]), float(freq_range[1])
        if lo >= hi:
            raise ValueError(f"Invalid freq_range [{lo}, {hi}]: lo must be < hi.")
        if mode not in ("max", "min", "mean"):
            raise ValueError(
                f"freq_range objective {obj.get('name')!r} requires explicit constraint/aggregation "
                f"('max', 'min', or 'mean'); refusing to default to 'min'."
            )
        eps = max(1e-9, (hi - lo) * 1e-9)
        sub = [v for fr, v in rows if (lo - eps) <= fr <= (hi + eps)]
        if not sub:
            raise ValueError(
                f"No frequency points in requested band [{lo}, {hi}] {target_unit} "
                f"(CSV spans [{min_f}, {max_f}] {target_unit})."
            )
        if mode == "max":
            return max(sub)
        if mode == "mean":
            return sum(sub) / len(sub)
        return min(sub)

    if target_freq is not None:
        tf = float(target_freq)
        tol = float(obj["freq_tol"]) if obj.get("freq_tol") is not None else max(1e-3, abs(tf) * 0.02)
        nearest_f, nearest_v = min(rows, key=lambda pair: abs(pair[0] - tf))
        if abs(nearest_f - tf) > tol:
            raise ValueError(
                f"Target frequency {tf} {target_unit} not present within tolerance {tol} "
                f"(nearest={nearest_f} {target_unit}, CSV spans [{min_f}, {max_f}] {target_unit})."
            )
        return nearest_v

    vals = [v for _, v in rows]
    if mode == "max":
        return max(vals)
    if mode == "min":
        return min(vals)
    if mode == "mean":
        return sum(vals) / len(vals)
    if mode:
        raise ValueError(f"Unsupported aggregation mode {mode!r}; expected 'max', 'min', or 'mean'.")
    return min(vals) if str(obj.get("target") or "minimize").lower() == "minimize" else max(vals)


class HFSSBackend(ABC):
    """Unified simulation evaluation backend interface."""

    name: str = "base"
    data_source: str = "failed"

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def evaluate(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str]) -> dict[str, float]:
        ...

    def metadata(self) -> dict[str, Any]:
        return {"backend": self.name, "data_source": self.data_source}

    def close(self) -> None:
        return None


class MockBenchmarkBackend(HFSSBackend):
    """Zero-license analytical antenna proxy and MOEA benchmark evaluator."""

    name = "mock_benchmark"
    data_source = "mock_simulation"

    def __init__(self, benchmark: str = "patch_dual_obj", sleep_sec: float = 0.0) -> None:
        self.benchmark = benchmark or "patch_dual_obj"
        self.sleep_sec = max(0.0, float(sleep_sec))

    def connect(self) -> None:
        return None

    def evaluate(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str]) -> dict[str, float]:
        if self.sleep_sec:
            time.sleep(self.sleep_sec)
        return eval_benchmark(self.benchmark, params, objectives)


class PyAEDTBackend(HFSSBackend):
    """Multi-version PyAEDT adapter (ansys.aedt.core >= 0.18 and legacy pyaedt < 0.18)."""

    name = "pyaedt"
    data_source = "real_hfss"

    def __init__(self, hfss_cfg: dict[str, Any], *, run_dir: Path | None = None, run_id: str = "") -> None:
        self.cfg = hfss_cfg
        self.project_path = str(hfss_cfg.get("project_path") or "").strip()
        self.design_name = str(hfss_cfg.get("design_name") or "").strip() or None
        self.setup_name = str(hfss_cfg.get("setup_name") or "Setup1").strip()
        self.sweep_name = str(hfss_cfg.get("sweep_name") or "Sweep").strip()
        self.version = _format_aedt_version(str(hfss_cfg.get("version") or "")) or None
        self.non_graphical = bool(hfss_cfg.get("non_graphical", True))
        self.copy_project_for_run = bool(hfss_cfg.get("copy_project_for_run", True))
        self.copy_results = bool(hfss_cfg.get("copy_results", False))
        self.far_field_setup = str(hfss_cfg.get("far_field_setup") or "").strip()
        self.port = hfss_cfg.get("port")
        self.run_dir = run_dir
        self.run_id = run_id
        self.app: Any = None
        self._proj_info: dict[str, Any] = {}
        self._locks: list[CrossProcessLock] = []

    def metadata(self) -> dict[str, Any]:
        return {"backend": self.name, "data_source": self.data_source, **self._proj_info}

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

        self._proj_info = prepare_project_copy(
            self.project_path,
            self.run_dir,
            copy_project_for_run=self.copy_project_for_run,
            copy_results=self.copy_results,
        )
        work_path = self._proj_info["working_project_path"]

        # Lock working copy (and global solve queue unless explicitly opted out).
        locks_to_take: list[CrossProcessLock] = [
            CrossProcessLock(_normalize_path_key(work_path), label=work_path, run_id=self.run_id)
        ]
        if bool(self.cfg.get("use_solve_queue_lock", True)):
            locks_to_take.append(
                CrossProcessLock("hfss_global_solve_queue", label="HFSS global solve queue", run_id=self.run_id)
            )
        acquired: list[CrossProcessLock] = []
        try:
            for lk in locks_to_take:
                lk.acquire()
                acquired.append(lk)
        except Exception:
            for lk in reversed(acquired):
                lk.release()
            raise
        self._locks = acquired

        kwargs: dict[str, Any] = {
            "project": work_path,
            "design": self.design_name,
            "version": self.version,
            "new_desktop": True,
            "close_on_exit": False,
            "non_graphical": self.non_graphical,
            "remove_lock": False,
        }
        if self.port:
            kwargs["port"] = int(self.port)
        try:
            self.app = HfssCls(**kwargs)
        except Exception:
            for lk in reversed(self._locks):
                lk.release()
            self._locks = []
            raise

    def evaluate(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str]) -> dict[str, float]:
        if self.app is None:
            self.connect()
        for k, v in params.items():
            unit = units.get(k, "")
            self.app[k] = f"{v}{unit}"

        analyze_ok = self.app.analyze(setup=self.setup_name)
        if analyze_ok is False:
            raise RuntimeError(f"HFSS analyze returned failure for setup {self.setup_name!r}; aborting without reading stale data.")

        save_ok = self.app.save_project()
        if save_ok is False:
            raise RuntimeError(f"HFSS save_project returned failure for setup {self.setup_name!r}; refusing to trust unsaved results.")

        results: dict[str, float] = {}
        eval_tag = uuid.uuid4().hex[:8]
        with tempfile.TemporaryDirectory(prefix="hfss_opt_") as td:
            ores = self.app.odesign.GetModule("ReportSetup")
            for idx, obj in enumerate(objectives):
                formula = str(obj.get("formula") or "dB(S(1,1))")
                is_ff = _is_far_field_objective(obj)
                report_type = str(obj.get("report_type") or ("Far Fields" if is_ff else "Modal Solution Data"))
                rname = f"__kopt_{eval_tag}_{idx}"
                csv_p = Path(td) / f"obj_{eval_tag}_{idx}.csv"
                if csv_p.exists():
                    csv_p.unlink()
                sol = f"{self.setup_name} : {self.sweep_name}" if self.sweep_name else f"{self.setup_name} : LastAdaptive"
                try:
                    ores.DeleteReports([rname])
                except Exception:
                    pass
                if report_type.lower() == "far fields":
                    ctx_name = str(obj.get("context") or self.far_field_setup or "").strip()
                    if not ctx_name:
                        raise ValueError(
                            f"Far-field objective {obj.get('name')!r} requires `context` or `hfss.far_field_setup` "
                            f"(e.g. 'Infinite Sphere1')."
                        )
                    report_ctx = ["Context:=", ctx_name, "Domain:=", "Sweep"]
                else:
                    report_ctx = ["Domain:=", "Sweep"]
                t_before = time.time() - 0.1
                ores.CreateReport(
                    rname, report_type, "Rectangular Plot", sol,
                    report_ctx, ["Freq:=", ["All"]],
                    ["X Component:=", "Freq", "Y Component:=", [formula]],
                )
                ores.ExportToFile(rname, str(csv_p))
                if not csv_p.is_file() or csv_p.stat().st_size == 0:
                    raise RuntimeError(f"HFSS ExportToFile produced no data for {obj.get('name')!r}.")
                if csv_p.stat().st_mtime < t_before:
                    raise RuntimeError(f"HFSS ExportToFile produced stale CSV for {obj.get('name')!r}.")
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
        for lk in reversed(self._locks):
            lk.release()
        self._locks = []


class ComScriptBackend(HFSSBackend):
    """Windows native `ansysedt.exe -ng -RunScriptAndExit` backend (works WITHOUT PyAEDT!)."""

    name = "com_script"
    data_source = "real_hfss"

    def __init__(self, hfss_cfg: dict[str, Any], *, run_dir: Path | None = None, run_id: str = "") -> None:
        self.cfg = hfss_cfg
        self.project_path = str(hfss_cfg.get("project_path") or "").strip()
        self.design_name = str(hfss_cfg.get("design_name") or "").strip()
        self.setup_name = str(hfss_cfg.get("setup_name") or "Setup1").strip()
        self.sweep_name = str(hfss_cfg.get("sweep_name") or "Sweep").strip()
        self.exe_path = str(hfss_cfg.get("exe_path") or "").strip()
        self.timeout_sec = max(30, int(hfss_cfg.get("eval_timeout_sec") or 600))
        self.non_graphical = bool(hfss_cfg.get("non_graphical", True))
        self.copy_project_for_run = bool(hfss_cfg.get("copy_project_for_run", True))
        self.copy_results = bool(hfss_cfg.get("copy_results", False))
        self.far_field_setup = str(hfss_cfg.get("far_field_setup") or "").strip()
        self.run_dir = run_dir
        self.run_id = run_id
        self._proj_info: dict[str, Any] = {}
        self._working_path = ""

    def metadata(self) -> dict[str, Any]:
        return {"backend": self.name, "data_source": self.data_source, **self._proj_info}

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
        self._proj_info = prepare_project_copy(
            self.project_path,
            self.run_dir,
            copy_project_for_run=self.copy_project_for_run,
            copy_results=self.copy_results,
        )
        self._working_path = self._proj_info["working_project_path"]

    def build_ironpython_script(
        self,
        params: dict[str, float],
        objectives: list[dict[str, Any]],
        units: dict[str, str],
        out_dir: Path,
        *,
        project_path_override: str = "",
        eval_tag: str = "",
    ) -> str:
        """Build safe IronPython script for `ansysedt -RunScriptAndExit` operating on the working copy."""
        target_proj = project_path_override or self._working_path or self.project_path
        tag = eval_tag or uuid.uuid4().hex[:8]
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
            rname = f"__kopt_{tag}_{idx}"
            formula = str(obj.get("formula") or "dB(S(1,1))")
            is_ff = _is_far_field_objective(obj)
            report_type = str(obj.get("report_type") or ("Far Fields" if is_ff else "Modal Solution Data"))
            if report_type.lower() == "far fields":
                ctx_name = str(obj.get("context") or self.far_field_setup or "").strip()
                if not ctx_name:
                    raise ValueError(
                        f"Far-field objective {obj.get('name')!r} requires `context` or `hfss.far_field_setup`."
                    )
                ctx_json = json.dumps(["Context:=", ctx_name, "Domain:=", "Sweep"])
            else:
                ctx_json = json.dumps(["Domain:=", "Sweep"])
            csv_p = str(out_dir / f"obj_{tag}_{idx}.csv")
            export_lines.extend([
                f'    try: oReport.DeleteReports([{json.dumps(rname)}])',
                '    except Exception: pass',
                f'    oReport.CreateReport({json.dumps(rname)}, {json.dumps(report_type)}, "Rectangular Plot", {json.dumps(sol)}, {ctx_json}, ["Freq:=", ["All"]], ["X Component:=", "Freq", "Y Component:=", [{json.dumps(formula)}]])',
                f'    oReport.ExportToFile({json.dumps(rname)}, {json.dumps(csv_p)})',
            ])
        design_expr = f'oProject.SetActiveDesign({json.dumps(self.design_name)})' if self.design_name else 'oProject.GetActiveDesign()'
        sentinel = str(out_dir / f"done_{tag}.json")
        lines = [
            "import json, ScriptEnv",
            'ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")',
            "oDesktop.RestoreWindow()",
            "try:",
            f"    oProject = oDesktop.OpenProject({json.dumps(str(Path(target_proj).resolve()))})",
            f"    oDesign = {design_expr}",
            *set_vars_lines,
            f"    oDesign.Analyze({json.dumps(self.setup_name)})",
            "    oProject.Save()",
            '    oReport = oDesign.GetModule("ReportSetup")',
            *export_lines,
            f'    f = open({json.dumps(sentinel)}, "w")',
            f'    f.write(json.dumps({{"ok": True, "tag": {json.dumps(tag)}}}))',
            "    f.close()",
            "    oProject.Close()",
            "finally:",
            "    ScriptEnv.Shutdown()",
        ]
        return "\n".join(lines) + "\n"

    def evaluate(self, params: dict[str, float], objectives: list[dict[str, Any]], units: dict[str, str]) -> dict[str, float]:
        if not self.exe_path or not self._working_path:
            self.connect()
        eval_tag = uuid.uuid4().hex[:8]
        with CrossProcessLock(_normalize_path_key(self._working_path), label=self._working_path, run_id=self.run_id):
            with tempfile.TemporaryDirectory(prefix="hfss_com_") as td:
                td_p = Path(td)
                py_script = td_p / "eval_step.py"
                py_script.write_text(
                    self.build_ironpython_script(params, objectives, units, td_p, eval_tag=eval_tag),
                    encoding="utf-8",
                )
                cmd = [self.exe_path]
                if self.non_graphical:
                    cmd.append("-ng")
                cmd += ["-RunScriptAndExit", str(py_script)]
                t_before = time.time() - 0.1
                r = subprocess.run(cmd, cwd=str(td_p), capture_output=True, text=True, timeout=self.timeout_sec, creationflags=_NO_WINDOW)
                if r.returncode != 0:
                    raise RuntimeError(f"HFSS script exited with code {r.returncode}: {(r.stderr or r.stdout)[-400:]}")
                sentinel = td_p / f"done_{eval_tag}.json"
                if not sentinel.is_file():
                    raise RuntimeError("HFSS script exited without writing completion sentinel; refusing stale exports.")
                results: dict[str, float] = {}
                for idx, obj in enumerate(objectives):
                    csv_p = td_p / f"obj_{eval_tag}_{idx}.csv"
                    if not csv_p.is_file() or csv_p.stat().st_size == 0:
                        raise RuntimeError(f"Expected HFSS export missing or empty: {csv_p.name}")
                    if csv_p.stat().st_mtime < t_before:
                        raise RuntimeError(f"HFSS export timestamp predates solve: {csv_p.name}")
                    results[obj["name"]] = _extract_objective_from_csv(csv_p, obj)
                return results


def resolve_backend_name(backend_name: str, hfss_cfg: dict[str, Any] | None = None, probe_fn: Any = None) -> str:
    """Resolve backend strictly: NEVER fall back to `mock_benchmark` when `project_path` is set."""
    cfg = hfss_cfg or {}
    proj = str(cfg.get("project_path") or "").strip()
    name = (backend_name or "auto").strip().lower()
    if name == "mock_benchmark" and proj:
        raise ValueError(
            "Refusing to run `mock_benchmark` when `hfss.project_path` is specified. "
            "Clear `hfss.project_path` for offline simulation or select `pyaedt`/`com_script`."
        )
    if name == "auto":
        if proj:
            if not Path(proj).is_file():
                raise FileNotFoundError(f"HFSS project not found: {proj}")
            fn = probe_fn or probe_environment
            pinfo = fn(str(cfg.get("exe_path") or ""))
            real_backends = [b for b in (pinfo.get("available_backends") or []) if b in ("pyaedt", "com_script")]
            if not real_backends:
                raise RuntimeError(
                    "Real HFSS backend unavailable (neither `pyaedt` nor `com_script` is ready). "
                    "Refusing to silently fall back to `mock_benchmark` for an explicit `.aedt` project."
                )
            return real_backends[0]
        return "mock_benchmark"
    if name in ("pyaedt", "com_script", "mock_benchmark"):
        if name in ("pyaedt", "com_script") and (not proj or not Path(proj).is_file()):
            raise FileNotFoundError(f"HFSS project not found: {proj}")
        return name
    raise ValueError(f"Unknown backend {backend_name!r}; expected one of: auto, pyaedt, com_script, mock_benchmark")


def create_backend(
    backend_name: str,
    hfss_cfg: dict[str, Any] | None = None,
    benchmark: str = "patch_dual_obj",
    *,
    run_dir: Path | None = None,
    run_id: str = "",
    probe_fn: Any = None,
) -> HFSSBackend:
    """Resolve and instantiate the requested backend with strict real-vs-mock separation."""
    cfg = hfss_cfg or {}
    name = resolve_backend_name(backend_name, cfg, probe_fn=probe_fn)
    if name == "mock_benchmark":
        return MockBenchmarkBackend(
            benchmark=benchmark or str(cfg.get("benchmark") or "patch_dual_obj"),
            sleep_sec=float(cfg.get("mock_sleep_sec") or 0.0),
        )
    if name == "pyaedt":
        return PyAEDTBackend(cfg, run_dir=run_dir, run_id=run_id)
    if name == "com_script":
        return ComScriptBackend(cfg, run_dir=run_dir, run_id=run_id)
    raise ValueError(f"Unknown backend {name!r}")
