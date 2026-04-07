# xrd2struc + RAG: Project Summary

For the current code-faithful tensor diagram, see [XRD2STRUC_FLOW_RAG_INFOFLOW.md](XRD2STRUC_FLOW_RAG_INFOFLOW.md).

## 1. xrd2struc Overview (Baseline)

`xrd2struc` is a flow-based crystal structure generation model. Given a powder XRD pattern and a chemical formula, it predicts the full crystal structure (fractional coordinates, atom types, lattice parameters).

### Pipeline

```
XRD (7500-dim) ──► XRD Encoder (256-dim) ──► CSPNet Decoder ──► Structure
                                                    ▲
                              Formula (atom types) ─┘
```

### Key Components

- **XRD Encoder** (`pxrdgen/model/encoder_xrd.py`): Transformer (4 layers, 4 heads) or CNN (9 conv layers). Outputs 256-dim embedding. Pre-trained via contrastive learning (NT-Xent loss).
- **CSPNet Decoder** (`pxrdgen/model/cspnet.py`): Message-passing GNN. 6 layers, 512 hidden dim. Generates fractional coordinates and lattice parameters.
- **CSPFlow** (`pxrdgen/model/flow_shift_align.py`): Flow-based generator with 1000 timesteps. Handles coordinate alignment via optimal transport.

### Training

```bash
cd code/xrd2struc && export PXRDGEN_WORKPATH=$PWD
python main.py expname=flow_T model=flow data.file_path=/path/to/mp20
```

---

## 2. RAG Extension

### Motivation

The baseline model encodes XRD purely through a learned encoder. RAG augments this by retrieving structurally similar crystals from a database at inference time, providing additional structural context to the decoder.

### Architecture: CSPFlowRAG

```
XRD ──► XRD Encoder (frozen) ──► xrd_emb (256-dim)
                                       │
                                  FAISS retrieval
                                       │
                              top-K struct_embs (K×256-dim)
                                       │
                              softmax weighting (τ=0.02)
                                       │
                              weighted sum ──► retrieved_emb
                                       │
                              MLP(concat(xrd_emb, retrieved_emb))
                                       │
                                  fused_emb ──► CSPNet Decoder ──► Structure
```

**Key design choices:**
- XRD encoder is frozen (preserves CL cross-modal alignment)
- Retrieval is cross-modal: query with XRD embedding, retrieve structure embeddings
- Aggregation: temperature-scaled softmax weighting (`τ = 0.02`)
- Fusion: MLP on concatenated `[xrd_emb; retrieved_emb]`
- Training uses self-exclusion (query's own mp_id excluded from retrieval)

### Retrieval Database (`retrieval_db/`)

Built separately per split (train / valid / test):

| File | Contents |
|------|----------|
| `faiss_index.bin` | IndexFlatIP on L2-normalized 256-dim structure embeddings |
| `data.pt` | Embeddings, lattices, coords, atom types, mp_ids |
| `metadata.json` | Build config, normalization stats, encoder type |

Train split: **27,136 samples**, built with Transformer encoder (`CL_T_0_05.ckpt`).

Build command:
```bash
python scripts/build_retrieval_db.py
```

### Config (`conf/model/flow_rag.yaml`)

```yaml
_target_: pxrdgen.model.flow_shift_align.CSPFlowRAG
retrieval_db_path: ${workpath}/retrieval_db/train
retrieval_k: 3
retrieval_temperature: 0.02
encoder_xrd_fix: true
encoder_xrd_ckpt: CL_T_0_05.ckpt
```

### Training

```bash
python main.py expname=flow_rag model=flow_rag data.file_path=/path/to/mp20
```

---

## 3. Evaluation & Comparison

### Metrics

- **StructureMatcher** (pymatgen): binary match with `stol=0.5`, `angle_tol=10°`
- **RMSE**: structure distance (lower is better)
- **Improvement**: `baseline_rmse − rag_rmse` (positive = RAG better)

### Results Summary (`rag_comparison/comparison_summary.json`)

**Top improved** (RAG >> baseline):

| Sample | RAG RMSE | Baseline RMSE | Improvement |
|--------|----------|---------------|-------------|
| 7875 | 0.013 | 0.494 | +0.481 |
| 5380 | 0.028 | 0.496 | +0.468 |
| 7797 | — | — | +0.45+ |
| 0947 | — | — | +0.44+ |
| 2662 | — | — | +0.43+ |

**Top non-improved** (baseline >> RAG):

| Sample | RAG RMSE | Baseline RMSE | Improvement |
|--------|----------|---------------|-------------|
| 3700 | 0.494 | 0.007 | −0.487 |
| 2752 | 0.498 | 0.012 | −0.486 |
| 7862 | — | — | −0.49+ |
| 6552 | — | — | −0.48+ |
| 2172 | — | — | −0.48+ |

### Comparison Script

```bash
python scripts/compare_rag_baseline.py \
  --rag_model_path outputs/<date>/flow_rag \
  --baseline_model_path outputs/<date>/flow_T
```

Outputs per sample: `gt.cif`, `rag_generated.cif`, `baseline_generated.cif`, `retrieved_rank1/2/3.cif`, `match_rmse.json`.

---

## 4. Visualization Scripts

### CIF → PNG (`scripts/batch_cif_to_png.py`)

Renders CIF files to PNG using OVITO:
- Orthographic projection, camera direction `(2, 1, −1)`
- 1200×1200 px, white background, `TachyonRenderer(shadows=False)`
- Recursively processes subdirectories, preserving structure

```bash
python scripts/batch_cif_to_png.py \
  --input_dir rag_comparison \
  --output_dir rag_comparison_png \
  --no_validate
```

### Comparison Grid (`scripts/make_comparison_grid.py`)

Assembles per-sample PNGs into a grid image:
- Rows = samples, columns = `gt | baseline | rag | rank1 | rank2 | rank3`
- One grid per category (improved / non_improved), 300 dpi

```bash
python scripts/make_comparison_grid.py \
  --png_dir rag_comparison_png \
  --output_dir rag_comparison_grids
```

Output: `rag_comparison_grids/improved.png`, `rag_comparison_grids/non_improved.png`

---

## 5. File Map

```
code/xrd2struc/
├── pxrdgen/
│   ├── model/
│   │   ├── flow_shift_align.py     # CSPFlow + CSPFlowRAG
│   │   ├── encoder_xrd.py          # XRD encoders (Transformer / CNN)
│   │   └── cspnet.py               # GNN decoder
│   └── retrieval/
│       └── retriever.py            # XRDRetriever (FAISS)
├── conf/model/
│   ├── flow.yaml                   # Baseline config
│   └── flow_rag.yaml               # RAG config
├── retrieval_db/                   # Pre-built FAISS databases
├── scripts/
│   ├── build_retrieval_db.py       # Build FAISS index
│   ├── analyze_retrieval.py        # Retrieval quality analysis
│   ├── compare_rag_baseline.py     # RAG vs baseline evaluation
│   ├── batch_cif_to_png.py         # CIF → PNG (OVITO)
│   └── make_comparison_grid.py     # PNG → comparison grid
├── rag_comparison/                 # CIF outputs + metrics
├── rag_comparison_png/             # OVITO-rendered PNGs
└── rag_comparison_grids/           # Final grid images
```
