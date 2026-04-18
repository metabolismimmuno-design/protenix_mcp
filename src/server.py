"""FastMCP server for Protenix structure prediction on Modal.

Protenix (https://github.com/bytedance/Protenix) is an open-source
PyTorch reproduction of AlphaFold 3, supporting protein, DNA, RNA,
ligand, and ion inputs.

Wraps ~/biomodals/modal_protenix.py (deployed once via `modal deploy`)
and exposes 5 tools:
  protenix_predict     — submit structure prediction (async)
  protenix_get_status  — poll Modal FunctionCall state
  protenix_get_result  — fetch CIF files + confidence scores
  protenix_cancel      — cancel a running job
  protenix_list_jobs   — list recent jobs (newest first)

Requires:
  modal deploy ~/biomodals/modal_protenix.py
once before first use, so that
  modal.Function.from_name("protenix", "run_prediction_zip")
resolves.

Notes:
- Protenix accepts FASTA or native JSON input.
- FASTA header format: >{entity_type}|{chain_id}|{description}
  Entity types: protein, dna, rna, ligand, ion
  Example: >protein|A|nanobody
- For complexes, provide multiple FASTA entries or use JSON format.
- Output includes .cif structure files and _summary_confidence.json per seed.
- use_msa=True (default) gives better accuracy but takes longer (~5-10 min).
- use_msa=False is faster (~1-3 min) for quick screening.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP

from utils import (
    JobStore,
    SchemaError,
    classify_modal_exception,
    ensure_cache_dirs,
    extract_protenix_zip,
    generate_job_id,
    log_path,
    make_error,
    make_success,
    require_absolute_path,
    setup_paths,
    summarize_files,
    utcnow_iso,
    validate_run_name,
    validate_seeds,
)

setup_paths()
ensure_cache_dirs()

mcp = FastMCP("protenix_mcp")
store = JobStore()

PROTENIX_APP = "protenix"
PROTENIX_FN = "run_prediction_fast"   # 快速路径：只返回 JSON，CIF 存 Volume
PROTENIX_FN_LEGACY = "run_prediction_zip"  # 兼容旧 job（返回完整 ZIP）
PROTENIX_CIF_FN = "get_cif_zip"       # 按需从 Volume 拉 CIF

DEFAULT_MODEL = "protenix_base_20250630_v1.0.0"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _lookup_protenix_function():
    """Resolve the deployed Protenix Modal function. Lazy import."""
    import modal  # noqa: WPS433

    try:
        return modal.Function.from_name(PROTENIX_APP, PROTENIX_FN)
    except AttributeError:
        return modal.Function.lookup(PROTENIX_APP, PROTENIX_FN)


def _apply_runtime_overrides(fn, gpu: Optional[str], timeout_min: Optional[int]):
    """Apply GPU/timeout overrides via with_options if supported."""
    warnings: List[str] = []
    if gpu is None and timeout_min is None:
        return fn, warnings

    kwargs: Dict[str, Any] = {}
    if gpu is not None:
        kwargs["gpu"] = gpu
    if timeout_min is not None:
        kwargs["timeout"] = timeout_min * 60

    with_options = getattr(fn, "with_options", None)
    if with_options is None:
        warnings.append(
            "This modal version does not support with_options(); "
            f"falling back to deploy-time settings (requested: {kwargs})."
        )
        return fn, warnings

    try:
        return with_options(**kwargs), warnings
    except Exception as e:
        warnings.append(
            f"with_options({kwargs}) failed: {type(e).__name__}: {e}. "
            "Falling back to deploy-time settings."
        )
        return fn, warnings


def _resolve_run_dir(output_dir: str, run_name: Optional[str]) -> Dict[str, Any]:
    out_abs = require_absolute_path(output_dir, "output_dir")
    out_abs.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        from datetime import datetime
        run_name = datetime.now().strftime("%y%m%d%H%M")
    else:
        validate_run_name(run_name)
    run_dir = (out_abs / run_name).resolve()
    return {"output_dir": str(out_abs), "run_name": run_name, "run_dir": str(run_dir)}


def _refresh_modal_state(data: Dict[str, Any]) -> Dict[str, Any]:
    """Poll Modal once for pending/running jobs and update state if done."""
    if data.get("status") not in ("pending", "running"):
        return data

    call_id = data.get("modal_call_id")
    if not call_id:
        return data

    try:
        import modal  # noqa: WPS433

        call = modal.FunctionCall.from_id(call_id)
        try:
            call.get(timeout=0)
        except TimeoutError:
            if data.get("status") == "pending":
                return store.update(data["job_id"], status="running")
            return data
        except Exception as exc:
            err = classify_modal_exception(exc)
            return store.update(
                data["job_id"],
                status="failed",
                error=err,
                finished_at=utcnow_iso(),
            )

        return store.update(
            data["job_id"],
            status="completed",
            finished_at=utcnow_iso(),
        )
    except ImportError:
        return store.update(
            data["job_id"],
            status="failed",
            error=make_error("MODAL_NOT_INSTALLED",
                              "modal python package not available in MCP env"),
            finished_at=utcnow_iso(),
        )


# ---------------------------------------------------------------------------
# Tool: protenix_predict
# ---------------------------------------------------------------------------

@mcp.tool()
def protenix_predict(
    input_str: str,
    output_dir: str,
    input_name: str = "input",
    seeds: str = "42",
    use_msa: bool = True,
    model_name: str = DEFAULT_MODEL,
    run_name: Optional[str] = None,
    gpu: Optional[str] = None,
    timeout_min: Optional[int] = None,
) -> dict:
    """Submit a Protenix (AF3) structure prediction job (detached, async).

    Protenix is an open-source reproduction of AlphaFold 3 supporting
    protein, DNA, RNA, ligand, and ion inputs.

    FASTA format (multi-entity):
        >protein|A|description
        SEQUENCE
        >dna|B|description
        ATCGATCG

    Entity types: protein | dna | rna | ligand | ion
    For single-protein input, a simple >protein|A|name header works.

    All file paths must be absolute.

    Args:
        input_str: FASTA string (see format above) or native Protenix JSON.
        output_dir: Absolute directory where per-run output folders are written.
        input_name: Name for the prediction job (used as output prefix).
        seeds: Comma-separated integer seeds (e.g. "42" or "42,43,44").
            More seeds = better sampling but longer runtime.
        use_msa: Whether to run MSA lookup (default True).
            True: slower (~5-15 min) but more accurate.
            False: faster (~1-3 min) for quick screening.
        model_name: Protenix checkpoint name (default: protenix_base_20250630_v1.0.0).
        run_name: Sub-folder under output_dir. Defaults to YYMMDDHHMM timestamp.
        gpu: GPU type override: "A10G" | "A100" | "H100". Defaults to deploy-time setting.
        timeout_min: Modal function timeout in minutes (5..120).

    Returns:
        On success: {"status": "ok", "job_id", "run_dir", "modal_call_id",
            "seeds", "use_msa", "warnings", "next_step"}.
        On error: {"status": "error", "error_code", "message", ...}.
    """
    warnings: List[str] = []

    # ---- schema validation ----
    try:
        if not input_str or not input_str.strip():
            raise SchemaError("INVALID_PARAM", "input_str cannot be empty")

        seeds = validate_seeds(seeds)
        seed_count = len(seeds.split(","))
        if seed_count > 10:
            warnings.append(f"Large seed count ({seed_count}); runtime will scale linearly.")

        run_info = _resolve_run_dir(output_dir, run_name)

        if gpu is not None and gpu not in {"A10G", "A100", "H100"}:
            raise SchemaError("INVALID_PARAM",
                               f"gpu must be 'A10G'|'A100'|'H100', got {gpu!r}")
        if timeout_min is not None and not (5 <= timeout_min <= 120):
            warnings.append(f"timeout_min {timeout_min} is outside recommended 5-120 range.")

        if use_msa is False:
            warnings.append(
                "use_msa=False: faster but less accurate. "
                "Use True for final structures."
            )
    except SchemaError as e:
        return e.as_response()

    # ---- spawn on Modal ----
    job_id = generate_job_id()
    try:
        fn = _lookup_protenix_function()
    except Exception as e:
        return make_error(
            "MODAL_LOOKUP_FAILED",
            f"Could not resolve modal function '{PROTENIX_APP}.{PROTENIX_FN}'. "
            f"Did you run 'modal deploy ~/biomodals/modal_protenix.py'? "
            f"Error: {type(e).__name__}: {e}",
        )

    fn_opt, opt_warnings = _apply_runtime_overrides(fn, gpu, timeout_min)
    warnings.extend(opt_warnings)

    try:
        call = fn_opt.spawn(
            input_str=input_str,
            input_name=input_name,
            seeds=seeds,
            use_msa=use_msa,
            model_name=model_name,
        )
    except Exception as e:
        return classify_modal_exception(e)

    modal_call_id = getattr(call, "object_id", None) or str(call)
    created_at = utcnow_iso()

    data = {
        "job_id": job_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": "pending",
        "modal_call_id": modal_call_id,
        "input_name": input_name,
        "seeds": seeds,
        "use_msa": use_msa,
        "model_name": model_name,
        "output_dir": run_info["output_dir"],
        "run_name": run_info["run_name"],
        "run_dir": run_info["run_dir"],
        "params": {
            "seeds": seeds,
            "use_msa": use_msa,
            "model_name": model_name,
            "gpu": gpu,
            "timeout_min": timeout_min,
        },
        "modal_fn": PROTENIX_FN,
        "log_path": str(log_path(job_id)),
        "warnings": warnings,
    }
    store.create(job_id, data)

    seed_count_str = f"{seed_count} seed{'s' if seed_count > 1 else ''}"
    msa_str = "MSA" if use_msa else "no-MSA"
    return make_success(
        job_id=job_id,
        state="pending",
        run_dir=run_info["run_dir"],
        modal_call_id=modal_call_id,
        seeds=seeds,
        use_msa=use_msa,
        log_path=str(log_path(job_id)),
        warnings=warnings,
        next_step=(
            f"Call protenix_get_status('{job_id}') to poll. "
            f"Typical runtime: {msa_str}, {seed_count_str} → "
            f"{'5-15' if use_msa else '1-3'} min on L40S. "
            f"Call protenix_get_result('{job_id}') when completed."
        ),
    )


# ---------------------------------------------------------------------------
# Tool: protenix_get_status
# ---------------------------------------------------------------------------

@mcp.tool()
def protenix_get_status(job_id: str) -> dict:
    """Return the current status of a submitted Protenix job.

    Side effect: if the job is pending/running, polls Modal once; promotes
    to completed/failed if the FunctionCall has finished.

    Args:
        job_id: The id returned from protenix_predict.

    Returns:
        {"status": "ok", "job_id", "state", "created_at", "elapsed_sec",
         "seeds", "use_msa", "modal_call_id", "run_dir", "error", "warnings"}
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    data = _refresh_modal_state(data)

    try:
        from datetime import datetime

        created = datetime.strptime(data["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        elapsed = int((datetime.utcnow() - created).total_seconds())
    except Exception:
        elapsed = None

    return make_success(
        job_id=job_id,
        state=data.get("status"),
        created_at=data.get("created_at"),
        updated_at=data.get("updated_at"),
        elapsed_sec=elapsed,
        seeds=data.get("seeds"),
        use_msa=data.get("use_msa"),
        modal_call_id=data.get("modal_call_id"),
        run_dir=data.get("run_dir"),
        error=data.get("error"),
        warnings=data.get("warnings", []),
    )


# ---------------------------------------------------------------------------
# Tool: protenix_get_result
# ---------------------------------------------------------------------------

@mcp.tool()
def protenix_get_result(job_id: str) -> dict:
    """Fetch results for a completed Protenix job.

    On the first call after completion this downloads the ZIP from Modal,
    extracts CIF structures and confidence JSONs to run_dir, and parses scores.
    Subsequent calls re-read from disk.

    Args:
        job_id: The id returned from protenix_predict.

    Returns:
        {"status": "ok", "job_id", "run_dir", "cif_files", "files",
         "confidence_scores": {seed: {ptm, iptm, ranking_score, ...}},
         "best_seed", "best_iptm"}
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    data = _refresh_modal_state(data)
    if data.get("status") != "completed":
        return make_error(
            "JOB_NOT_COMPLETED",
            f"Job {job_id} is in state={data.get('status')}",
            state=data.get("status"),
            modal_error=data.get("error"),
        )

    run_dir = Path(data["run_dir"])
    is_fast = data.get("modal_fn") == "run_prediction_fast"

    # ---- 判断是否已落盘 ----
    json_files = list(run_dir.glob("**/*summary_confidence*.json"))
    cif_files  = list(run_dir.glob("**/*.cif"))
    already_extracted = bool(json_files)

    if not already_extracted:
        # 首次拉取：从 Modal FunctionCall 下载
        try:
            import modal  # noqa: WPS433
            call = modal.FunctionCall.from_id(data["modal_call_id"])
            # 快速路径只有 JSON（几 KB），旧路径有完整 ZIP（几十 MB）
            zip_bytes = call.get(timeout=120)
        except Exception as e:
            return classify_modal_exception(e)

        if not isinstance(zip_bytes, (bytes, bytearray)):
            return make_error(
                "UNEXPECTED_OUTPUT",
                f"Expected bytes from Modal, got {type(zip_bytes).__name__}",
            )

        parsed = extract_protenix_zip(bytes(zip_bytes), run_dir)
        cif_files = [Path(p) for p in parsed["cif_files"]]
    else:
        # 已在磁盘，直接解析
        import json as _json
        import re
        confidence_scores = {}
        for jf in sorted(json_files):
            try:
                scores = _json.loads(jf.read_text())
                rel = str(jf.relative_to(run_dir))
                seed_m = re.search(r"seed_(\d+)", rel)
                sample_m = re.search(r"sample_(\d+)", rel)
                seed_key = f"seed_{seed_m.group(1) if seed_m else '0'}_sample_{sample_m.group(1) if sample_m else '0'}"
                confidence_scores[seed_key] = scores
            except Exception:
                pass

        best_seed, best_iptm = None, None
        for seed_key, scores in confidence_scores.items():
            iptm = scores.get("iptm") or scores.get("avg_iptm")
            if iptm is not None and (best_iptm is None or iptm > best_iptm):
                best_iptm = iptm
                best_seed = seed_key

        parsed = {
            "cif_files": sorted(str(f) for f in cif_files),
            "confidence_scores": confidence_scores,
            "best_seed": best_seed,
            "best_iptm": round(best_iptm, 4) if best_iptm is not None else None,
        }

    files = summarize_files(run_dir)
    input_name = data.get("input_name", "")

    extra = {}
    if is_fast and not cif_files:
        extra["cif_note"] = (
            f"CIF 结构文件已保存至 Modal Volume（protenix-results/{input_name}）。"
            f"调用 protenix_get_cif('{job_id}') 可按需下载到本地。"
        )

    return make_success(
        job_id=job_id,
        run_dir=str(run_dir),
        cif_files=parsed["cif_files"],
        confidence_scores=parsed["confidence_scores"],
        best_seed=parsed["best_seed"],
        best_iptm=parsed["best_iptm"],
        files=files,
        **extra,
    )


# ---------------------------------------------------------------------------
# Tool: protenix_get_cif
# ---------------------------------------------------------------------------

@mcp.tool()
def protenix_get_cif(job_id: str, output_dir: Optional[str] = None) -> dict:
    """按需从 Modal Volume 下载 CIF 结构文件（仅适用于 run_prediction_fast 提交的 job）。

    CIF 文件在预测时已自动保存到 Modal Volume，无需重新预测。
    本工具从 Volume 拉取并解压到本地 run_dir 的 cif/ 子目录。

    Args:
        job_id: protenix_predict 返回的 job_id。
        output_dir: 可选，覆盖存储目录（默认使用 job 的 run_dir）。

    Returns:
        {"status": "ok", "cif_files": [...], "run_dir": "..."}
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    if data.get("modal_fn") != "run_prediction_fast":
        return make_error(
            "NOT_SUPPORTED",
            "protenix_get_cif 仅支持 run_prediction_fast 提交的 job。"
            "旧 job（run_prediction_zip）的 CIF 已包含在 get_result 结果中。",
        )

    if data.get("status") != "completed":
        return make_error("JOB_NOT_COMPLETED", f"Job {job_id} state={data.get('status')}")

    input_name = data.get("input_name", "")
    dest_dir = Path(output_dir) if output_dir else Path(data["run_dir"])
    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        import modal  # noqa: WPS433
        try:
            cif_fn = modal.Function.from_name(PROTENIX_APP, PROTENIX_CIF_FN)
        except AttributeError:
            cif_fn = modal.Function.lookup(PROTENIX_APP, PROTENIX_CIF_FN)
        zip_bytes = cif_fn.remote(input_name=input_name)
    except Exception as e:
        return classify_modal_exception(e)

    import io, zipfile
    cif_files = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.namelist():
            if member.endswith(".cif"):
                dest = dest_dir / member
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))
                cif_files.append(str(dest))

    return make_success(
        job_id=job_id,
        run_dir=str(dest_dir),
        cif_files=sorted(cif_files),
        n_cif=len(cif_files),
    )


# ---------------------------------------------------------------------------
# Tool: protenix_cancel
# ---------------------------------------------------------------------------

@mcp.tool()
def protenix_cancel(job_id: str) -> dict:
    """Cancel a running Protenix job via modal.FunctionCall.cancel().

    Args:
        job_id: The id returned from protenix_predict.

    Returns:
        {"status": "ok", "job_id", "state"} or an error response.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    if data.get("status") in ("completed", "failed", "cancelled"):
        return make_success(
            job_id=job_id,
            state=data["status"],
            message="Job is already terminal; nothing to cancel.",
        )

    try:
        import modal  # noqa: WPS433

        call = modal.FunctionCall.from_id(data["modal_call_id"])
        call.cancel()
    except Exception as e:
        return make_error("CANCEL_FAILED", f"{type(e).__name__}: {e}", job_id=job_id)

    store.update(job_id, status="cancelled", finished_at=utcnow_iso())
    return make_success(job_id=job_id, state="cancelled")


# ---------------------------------------------------------------------------
# Tool: protenix_list_jobs
# ---------------------------------------------------------------------------

@mcp.tool()
def protenix_list_jobs(status: Optional[str] = None, limit: int = 20) -> dict:
    """List Protenix jobs, newest first.

    Args:
        status: Filter to one of pending|running|completed|failed|cancelled.
        limit: Max number of entries to return (default 20).

    Returns:
        {"status": "ok", "jobs": [...], "count": int}
    """
    if status is not None and status not in {
        "pending", "running", "completed", "failed", "cancelled",
    }:
        return make_error(
            "INVALID_PARAM",
            f"status must be pending|running|completed|failed|cancelled, got {status!r}",
        )
    if not isinstance(limit, int) or limit <= 0:
        return make_error("INVALID_PARAM", f"limit must be positive int, got {limit!r}")

    entries = store.list_all(status=status, limit=limit)
    brief = [
        {
            "job_id": d.get("job_id"),
            "state": d.get("status"),
            "input_name": d.get("input_name"),
            "seeds": d.get("seeds"),
            "use_msa": d.get("use_msa"),
            "created_at": d.get("created_at"),
            "run_dir": d.get("run_dir"),
            "modal_call_id": d.get("modal_call_id"),
        }
        for d in entries
    ]
    return make_success(jobs=brief, count=len(brief))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
