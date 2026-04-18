"""Shared utilities for protenix_mcp.

- Absolute-path validation (schema-layer rejections)
- JSON-backed JobStore with fcntl locking
- Protenix ZIP result parsing (CIF structures + confidence JSON)
- Unified error/success response formatting
"""

from __future__ import annotations

import fcntl
import io
import json
import os
import re
import secrets
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Path wiring
# ---------------------------------------------------------------------------

CACHE_ROOT = Path(
    os.environ.get("PROTENIX_MCP_CACHE", str(Path.home() / ".cache" / "protenix_mcp"))
)
JOBS_DIR = CACHE_ROOT / "jobs"
LOGS_DIR = CACHE_ROOT / "logs"


def ensure_cache_dirs() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def setup_paths() -> Dict[str, Path]:
    """Put src/ on sys.path so local modules are importable."""
    src_dir = Path(__file__).parent.resolve()
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return {"src_dir": src_dir, "cache_root": CACHE_ROOT}


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------

def make_error(error_code: str, message: str, **extra: Any) -> Dict[str, Any]:
    response = {"status": "error", "error_code": error_code, "message": message}
    response.update(extra)
    return response


def make_success(**data: Any) -> Dict[str, Any]:
    return {"status": "ok", **data}


# ---------------------------------------------------------------------------
# Schema-layer validation
# ---------------------------------------------------------------------------

_RUN_NAME_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")


class SchemaError(Exception):
    """Raised on schema-layer rejections."""

    def __init__(self, error_code: str, message: str, **extra: Any):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.extra = extra

    def as_response(self) -> Dict[str, Any]:
        return make_error(self.error_code, self.message, **self.extra)


def require_absolute_path(path_str: str, field: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        raise SchemaError(
            "REL_PATH",
            f"{field} must be absolute, got: {path_str}. "
            f"Use str(pathlib.Path(x).resolve()).",
            field=field,
        )
    return p


def validate_run_name(name: str) -> str:
    if not _RUN_NAME_RE.match(name):
        raise SchemaError(
            "INVALID_RUN_NAME",
            f"run_name must match ^[a-zA-Z0-9_\\-]{{1,64}}$, got: {name!r}",
        )
    return name


def validate_seeds(seeds: str) -> str:
    """Validate comma-separated integer seeds."""
    if not seeds or not seeds.strip():
        raise SchemaError("INVALID_PARAM", "seeds cannot be empty")
    for token in seeds.split(","):
        token = token.strip()
        if not token.isdigit():
            raise SchemaError(
                "INVALID_PARAM",
                f"seeds must be comma-separated integers, got token {token!r}",
            )
    return seeds.strip()


# ---------------------------------------------------------------------------
# Job identity
# ---------------------------------------------------------------------------

def generate_job_id() -> str:
    ts = datetime.now().strftime("%y%m%d_%H%M")
    suffix = secrets.token_hex(2)
    return f"protenix_{ts}_{suffix}"


def job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def log_path(job_id: str) -> Path:
    return LOGS_DIR / f"{job_id}.log"


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Job store (fcntl-locked JSON per job)
# ---------------------------------------------------------------------------

class JobStore:
    """Per-job JSON file with advisory file locks."""

    def __init__(self):
        ensure_cache_dirs()

    def create(self, job_id: str, data: Dict[str, Any]) -> Path:
        p = job_path(job_id)
        if p.exists():
            raise RuntimeError(f"Job file already exists: {p}")
        with open(p, "w") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                json.dump(data, f, indent=2)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return p

    def load(self, job_id: str) -> Optional[Dict[str, Any]]:
        p = job_path(job_id)
        if not p.exists():
            return None
        with open(p, "r") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                return json.load(f)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def update(self, job_id: str, **fields: Any) -> Dict[str, Any]:
        p = job_path(job_id)
        if not p.exists():
            raise FileNotFoundError(f"Job {job_id} not found")
        with open(p, "r+") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                data = json.load(f)
                data.update(fields)
                data["updated_at"] = utcnow_iso()
                f.seek(0)
                f.truncate()
                json.dump(data, f, indent=2)
                return data
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def list_all(
        self, status: Optional[str] = None, limit: int = 20
    ) -> List[Dict[str, Any]]:
        if not JOBS_DIR.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for p in JOBS_DIR.glob("protenix_*.json"):
            try:
                with open(p, "r") as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                    try:
                        data = json.load(f)
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except (json.JSONDecodeError, OSError):
                continue
            if status and data.get("status") != status:
                continue
            entries.append(data)
        entries.sort(key=lambda d: d.get("created_at", ""), reverse=True)
        return entries[:limit]


# ---------------------------------------------------------------------------
# Protenix output parsing
# ---------------------------------------------------------------------------

def extract_protenix_zip(zip_bytes: bytes, run_dir: Path) -> Dict[str, Any]:
    """Extract Protenix ZIP archive to run_dir and parse confidence scores.

    Protenix outputs (per seed):
      <name>/pred.model_idx_0.seed_<N>.sample_0.cif
      <name>/pred.model_idx_0.seed_<N>.sample_0_summary_confidence.json

    Args:
        zip_bytes: Raw ZIP bytes from Modal run_prediction_zip().
        run_dir: Destination directory for extracted files.

    Returns:
        {
            "cif_files": [str, ...],
            "confidence_scores": {seed: {ptm, iptm, ranking_score, ...}, ...},
            "best_seed": int or None,
            "best_iptm": float or None,
        }
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    cif_files: List[str] = []
    confidence_scores: Dict[str, Any] = {}

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.namelist():
            dest = run_dir / member
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))

            rel = member
            if rel.endswith(".cif"):
                cif_files.append(str(dest))
            elif "summary_confidence" in rel and rel.endswith(".json"):
                try:
                    scores = json.loads(zf.read(member))
                    # Extract seed from path (seed_42/) and sample from filename
                    seed_m = re.search(r"seed_(\d+)", rel)
                    sample_m = re.search(r"sample_(\d+)", rel)
                    seed_part = seed_m.group(1) if seed_m else "0"
                    sample_part = sample_m.group(1) if sample_m else "0"
                    seed_key = f"seed_{seed_part}_sample_{sample_part}"
                    confidence_scores[seed_key] = scores
                except (json.JSONDecodeError, KeyError):
                    pass

    # Find best seed by iptm (or ranking_score)
    best_seed = None
    best_iptm = None
    for seed_key, scores in confidence_scores.items():
        iptm = scores.get("iptm") or scores.get("avg_iptm")
        if iptm is not None:
            if best_iptm is None or iptm > best_iptm:
                best_iptm = iptm
                best_seed = seed_key

    return {
        "cif_files": sorted(cif_files),
        "confidence_scores": confidence_scores,
        "best_seed": best_seed,
        "best_iptm": round(best_iptm, 4) if best_iptm is not None else None,
    }


def summarize_files(run_dir: Path) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
    if not run_dir.exists():
        return files
    for p in sorted(run_dir.glob("**/*")):
        if p.is_file():
            try:
                size_kb = round(p.stat().st_size / 1024, 1)
            except OSError:
                size_kb = None
            files.append({
                "path": str(p.resolve()),
                "rel_path": str(p.relative_to(run_dir)),
                "size_kb": size_kb,
            })
    return files


# ---------------------------------------------------------------------------
# Modal error mapping
# ---------------------------------------------------------------------------

def classify_modal_exception(exc: BaseException, log_tail: str = "") -> Dict[str, Any]:
    """Map a Modal-side exception to an error response dict."""
    name = type(exc).__name__
    msg = str(exc)
    blob = f"{name}: {msg}\n{log_tail}".lower()

    if "out of memory" in blob or "oom" in blob:
        return make_error(
            "OOM",
            "Protenix ran out of GPU memory.",
            suggestion="Use a shorter sequence or fewer seeds, or switch to GPU=A100.",
            exception_type=name,
        )
    if "modulenotfounderror" in blob or "no module named" in blob:
        return make_error(
            "IMAGE_BUILD_INCOMPLETE",
            "Protenix Modal image appears incomplete (missing module).",
            suggestion="Retry once; the image may be rebuilding.",
            exception_type=name,
        )
    if "authentication" in blob or "unauthorized" in blob or "auth" in name.lower():
        return make_error(
            "MODAL_AUTH",
            f"Modal authentication failed: {msg}",
            suggestion="Run 'modal token new' to refresh credentials.",
            exception_type=name,
        )
    if "deadline exceeded" in blob or "streamterminatederror" in blob:
        return make_error(
            "MODAL_STREAM_TERMINATED",
            f"Modal stream terminated unexpectedly: {msg}",
            exception_type=name,
        )
    return make_error(
        "PROTENIX_RUNTIME_ERROR", f"{name}: {msg}", exception_type=name
    )
