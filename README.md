# protenix_mcp

FastMCP wrapper for Protenix structure prediction on Modal.

[Protenix](https://github.com/bytedance/Protenix) is ByteDance's open-source
PyTorch reproduction of AlphaFold 3, supporting protein, DNA, RNA, ligand,
and ion inputs.

Wraps `~/biomodals/modal_protenix.py` via the Modal Python SDK so calls return
immediately with a job id, and results (CIF + per-seed confidence JSON) can be
fetched later.

## Tools

- `protenix_predict(input_fasta_str | input_json_str, output_dir, use_msa=True, ...)` —
  spawn a structure prediction job on Modal; returns immediately with `job_id`.
- `protenix_get_status(job_id)` — poll Modal once, promote pending→running→
  completed/failed.
- `protenix_get_result(job_id)` — fetch `.cif` files +
  `_summary_confidence.json` per seed.
- `protenix_cancel(job_id)` — cancel via `modal.FunctionCall.cancel()`.
- `protenix_list_jobs(status=None, limit=20)` — list persisted jobs, newest
  first.

## Prerequisites

1. `modal` CLI installed and authenticated (`modal token new`).
2. Deploy the Protenix app once before using this MCP:
   ```bash
   modal deploy ~/biomodals/modal_protenix.py
   ```
   This registers `modal.Function.from_name("protenix", "run_prediction_zip")`.

## FASTA input format

```
>{entity_type}|{chain_id}|{description}
SEQUENCE...
```

Entity types: `protein`, `dna`, `rna`, `ligand`, `ion`.

Example (single nanobody chain):

```
>protein|A|nanobody
QVQLVESGGGLVQPGGSLRLSC...
```

For complexes, provide multiple FASTA entries or use the native JSON format.

## MSA toggle

| `use_msa` | Speed       | Accuracy |
| --------- | ----------- | -------- |
| `True` (default) | ~5-10 min  | Better |
| `False`          | ~1-3 min   | Quick screening |
