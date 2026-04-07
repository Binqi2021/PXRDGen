# RAG Implementation Changelog (xrd2struc)

## Overview

Added retrieval-augmented generation (RAG) to the xrd2struc flow model. The core idea: use CL-pretrained cross-modal alignment to retrieve similar structures from a FAISS database, then fuse the retrieved structure embeddings with the XRD embedding before feeding into the CSPNet decoder.

## Architecture

```
XRD input
  │
  ▼
xrd_encoder_T (frozen CL weights)
  │
  ▼
xrd_embedding (B, 256) ──► FAISS index (struc embeddings) ──► Top-K struc_embs
  │                                                                │
  │                         similarity-weighted aggregation ◄──────┘
  │                                    │
  ▼                                    ▼
  concat(xrd_emb, retrieved_emb) ──► MLP (512→256→256) ──► fused_emb (B, 256)
                                                                │
                                                                ▼
                                              CSPNet decoder (unchanged)
                                                                │
                                                          pred_l, pred_x
```

Key design decisions:
- **Pre-fusion**: retrieved embedding is fused with XRD embedding BEFORE the decoder, so CSPNet's `latent_dim` stays 512 (time_dim*2). Existing decoder checkpoints can warm-start.
- **Frozen encoder**: `encoder_xrd_fix: true`. Query embeddings must stay in the CL space to match the FAISS index.
- **Self-exclusion by mp_id**: during training, the query sample is excluded from retrieval results using Materials Project ID (stable, order-independent).
- **FAISS index on structure embeddings**: query is XRD embedding, database is structure embeddings. This is the correct cross-modal retrieval direction per CL training.

## Files Changed

### New files
- `code/xrd2struc/scripts/build_retrieval_db.py` — builds per-split FAISS databases
- `code/xrd2struc/pxrdgen/retrieval/__init__.py`
- `code/xrd2struc/pxrdgen/retrieval/retriever.py` — `XRDRetriever` class
- `code/xrd2struc/conf/model/flow_rag.yaml` — Hydra config for CSPFlowRAG

### Modified files
- `code/xrd2struc/pxrdgen/data/dataset.py` — added `mp_id` field to `XRDDataset.__getitem__`
- `code/xrd2struc/pxrdgen/model/flow_shift_align.py` — added `CSPFlowRAG` class (inherits `CSPFlow`)

## Retrieval Database

```
retrieval_db/
├── train/    ← used during training
├── valid/    ← for analysis
└── test/     ← for analysis
```

Each contains: `faiss_index.bin`, `data.pt`, `metadata.json`

`data.pt` fields:
- `struc_embeddings`: (N, 256) — FAISS index source
- `xrd_embeddings`: (N, 256) — analysis only
- `lattices`: (N, 6) — raw [a, b, c, α, β, γ]
- `num_atoms`: (N,)
- `frac_coords`: list of (n_i, 3) tensors
- `atom_types`: list of (n_i,) tensors
- `mp_ids`: list of str

Build command:
```bash
cd code/xrd2struc
python scripts/build_retrieval_db.py \
    --data_path ../../data/mp20 \
    --cl_ckpt ../../data/outs/CL/T_t_0_05/last_one.ckpt \
    --splits train valid test
```

Sanity check results (self-hit@1 = XRD query retrieves own structure as top-1):
- train: 47/100
- valid: 51/100
- test: 48/100

## Training

```bash
cd code/xrd2struc && export PXRDGEN_WORKPATH=$PWD
python main.py expname=flow_rag model=flow_rag data.file_path=../../data/mp20
```

Logged metrics: `top1_sim` (retrieval similarity), `xrd_ret_cos` (xrd-retrieval cosine).

## Bug Fixes & Improvements (Post-Implementation Review)

### Fixed issues
1. **Softmax without temperature** — `F.softmax(sims, dim=-1)` produced near-uniform weights for cosine similarities in [0.3, 0.7]. Added `retrieval_temperature` (default 0.05) to sharpen: `F.softmax(sims / tau, dim=-1)`.
2. **Encoder gradient leakage** — `self.xrd_encoder()` was called without `torch.no_grad()`. Even with `requires_grad=False` on parameters, the computation graph was still built. Wrapped encoder forward in `torch.no_grad()` block.
3. **Device mismatch** — Retriever returned CPU tensors, but `encoded_xrd` was on GPU. Added explicit `.to(self.device)` in `_encode_and_fuse`.
4. **Padding similarity = 0.0** — In `retrieve_with_exclusion`, padded slots used similarity 0.0, which still gets non-zero softmax weight. Changed to `-1e9` so softmax zeros them out.
5. **Dead code** — Removed unused `mp_id_to_idx` dict from retriever, removed `PLACEHOLDER_SAMPLE_LOOP` comment from sample method.
6. **Retriever device coupling** — Removed `device` parameter from `XRDRetriever`. Retriever now always returns CPU tensors; device transfer is the caller's responsibility.

### Known issues (to fix before training)
1. **Inference scripts hardcode CSPFlow** — `sample_flow.py` and `sample_flow_givenL.py` use `CSPFlow.load_from_checkpoint`. Need auto-detection of model class from checkpoint `_target_`.
2. **numpy array writability** — `data['struc_embeddings'].numpy()` shares memory with the torch tensor. Should add `.copy()` for safety.

## Design Decisions & Future Directions

### Decided
- **Temperature**: fixed hyperparameter in YAML (`retrieval_temperature: 0.05`), not learnable.
- **Speed optimization**: if retrieval becomes a bottleneck, use async prefetch (background thread retrieves next batch while current batch trains). Not needed yet.
- **Inference scripts**: auto-detect model class from checkpoint config, single unified script for both CSPFlow and CSPFlowRAG.
- **If RAG underperforms**: run baseline comparison first, then decide direction (gating, cross-attention, larger DB, etc.).

### Potential improvements (not yet decided)
- **Gating mechanism**: learnable scalar gate `g`, output = `g * fused + (1-g) * encoded_xrd`. Lets model ignore bad retrievals.
- **Cross-attention fusion**: replace softmax aggregation with cross-attention (Q=xrd_emb, K/V=struc_embs). More expressive but adds parameters.
- **Larger retrieval DB**: merge train+valid, or incorporate external crystal databases.
- **Retrieval-aware loss**: auxiliary loss encouraging retrieved structures to be close to ground truth.

## 2026-03-31: Clean Oracle Upper-Bound Path

### Motivation
- Existing oracle experiment injected GT structure embeddings, but still used retrieval-quality gate statistics (`top1/mean/gap/entropy`).
- For upper-bound testing this is not clean: gate behavior is tied to noisy-retrieval assumptions, while oracle retrieval is deterministic.

### Model Changes
- Added `OracleCleanFusion` in `code/xrd2struc/pxrdgen/model/flow_shift_align.py`.
- In oracle+clean mode, fusion bypasses retrieval-quality gate and uses minimal injection:
  - residual mode: `fused = xrd_emb + alpha * delta(struc_emb_gt)`
  - non-residual mode: `fused = alpha * delta(struc_emb_gt)`
- Added config switches in `code/xrd2struc/conf/model/flow_rag.yaml`:
  - `oracle_clean_fusion`
  - `oracle_clean_force_k1`
  - `oracle_clean_residual`
  - `oracle_clean_learn_alpha`
- Default oracle repetition changed to `oracle_repeat_gt: false`.
- When clean oracle is enabled, gate warmup is disabled and oracle retrieval can be forced to `k=1`.

### Evaluation Path Changes
- `code/xrd2struc/scripts/evaluate_flow.py` now supports `--oracle_clean` (must be used with `--oracle`).
- In `--oracle --oracle_clean`, script auto-overrides:
  - `retrieval_k=1`
  - `oracle_repeat_gt=false`
  - `gate_warmup_epochs=0`
  - clean oracle fusion enabled
- Output suffix for this mode: `_oracle_clean`.

### New SLURM Jobs
- Training: `slurm_jobs/full_rag_oracle_clean.sbatch`
- Evaluation: `slurm_jobs/eval_full_rag_oracle_clean.sbatch`

### Recommended Usage
```bash
# Train clean-oracle model
sbatch /public/home/huangtianqi/res/PXRDGen/slurm_jobs/full_rag_oracle_clean.sbatch

# Evaluate clean-oracle upper bound
sbatch /public/home/huangtianqi/res/PXRDGen/slurm_jobs/eval_full_rag_oracle_clean.sbatch
```
