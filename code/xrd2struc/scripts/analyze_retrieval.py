"""
Test set retrieval quality analysis with t-SNE.

Uses test set's own XRD embeddings to query test set's own structure embedding
FAISS index. Measures cross-modal alignment quality from CL pre-training.

Outputs:
1. t-SNE of XRD + structure embeddings, colored by crystal system
2. t-SNE colored by self-retrieval rank (how well XRD finds its own structure)
3. Similarity distribution histogram
4. Self-hit@K curve

Usage:
    cd code/xrd2struc
    python scripts/analyze_retrieval.py \
        --db_path retrieval_db/test \
        --output_dir retrieval_analysis \
        --n_tsne 2000
"""

import argparse
import json
import os
from pathlib import Path

import faiss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE


def load_db(db_path):
    db_path = Path(db_path)
    data = torch.load(db_path / 'data.pt', map_location='cpu')
    with open(db_path / 'metadata.json') as f:
        meta = json.load(f)
    index = faiss.read_index(str(db_path / 'faiss_index.bin'))
    return data, meta, index


def compute_self_retrieval(xrd_embs, index, N, max_k=20):
    """Query XRD embeddings against structure embedding index."""
    sims, indices = index.search(xrd_embs, max_k)
    # Self-rank: position where index i appears in retrieval results for query i
    self_ranks = np.full(N, max_k + 1)
    for i in range(N):
        hits = np.where(indices[i] == i)[0]
        if len(hits) > 0:
            self_ranks[i] = hits[0] + 1  # 1-indexed rank
    return sims, indices, self_ranks

def classify_crystal_system(lattices):
    """Classify crystal system from lattice params [a,b,c,alpha,beta,gamma]."""
    labels = []
    for lat in lattices:
        a, b, c, al, be, ga = lat
        tol_len, tol_ang = 0.1, 2.0
        eq_ab = abs(a - b) < tol_len
        eq_bc = abs(b - c) < tol_len
        eq_abc = eq_ab and eq_bc
        is_90 = lambda x: abs(x - 90) < tol_ang
        is_120 = lambda x: abs(x - 120) < tol_ang
        all_90 = is_90(al) and is_90(be) and is_90(ga)

        if eq_abc and all_90:
            labels.append('Cubic')
        elif eq_abc and abs(al - be) < tol_ang and abs(be - ga) < tol_ang and not all_90:
            labels.append('Trigonal')
        elif eq_ab and all_90 and not eq_bc:
            labels.append('Tetragonal')
        elif eq_ab and is_90(al) and is_90(be) and is_120(ga):
            labels.append('Hexagonal')
        elif all_90 and not eq_ab and not eq_bc:
            labels.append('Orthorhombic')
        elif is_90(al) and is_90(ga) and not is_90(be):
            labels.append('Monoclinic')
        else:
            labels.append('Triclinic')
    return labels


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading DB...")
    data, meta, index = load_db(args.db_path)
    N = meta['num_samples']
    xrd_embs = data['xrd_embeddings'].numpy().astype('float32')
    struc_embs = data['struc_embeddings'].numpy().astype('float32')
    lattices = data['lattices'].numpy()

    # --- 1. Self-retrieval analysis ---
    print(f"Running self-retrieval on {N} samples (max_k=20)...")
    sims, indices, self_ranks = compute_self_retrieval(xrd_embs, index, N, max_k=20)

    # Self-hit@K curve
    ks = [1, 3, 5, 10, 20]
    hit_rates = [np.mean(self_ranks <= k) for k in ks]
    print("Self-hit@K:")
    for k, hr in zip(ks, hit_rates):
        print(f"  @{k}: {hr:.4f} ({int(hr * N)}/{N})")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, hit_rates, 'o-', color='#2196F3', linewidth=2, markersize=8)
    ax.set_xlabel('K')
    ax.set_ylabel('Self-Hit Rate')
    ax.set_title(f'Self-Hit@K (test set, N={N})')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    for k, hr in zip(ks, hit_rates):
        ax.annotate(f'{hr:.2%}', (k, hr), textcoords="offset points",
                    xytext=(0, 10), ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, 'self_hit_at_k.png'), dpi=150)
    plt.close(fig)

    # --- 2. Top-1 similarity distribution ---
    top1_sims = sims[:, 0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(top1_sims, bins=50, color='#4CAF50', alpha=0.8, edgecolor='white')
    ax.axvline(np.mean(top1_sims), color='red', linestyle='--',
               label=f'mean={np.mean(top1_sims):.3f}')
    ax.set_xlabel('Top-1 Cosine Similarity')
    ax.set_ylabel('Count')
    ax.set_title('Top-1 Retrieval Similarity Distribution')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, 'top1_sim_dist.png'), dpi=150)
    plt.close(fig)

    # --- 3. t-SNE visualization ---
    n_tsne = min(args.n_tsne, N)
    rng = np.random.RandomState(42)
    idx = rng.choice(N, n_tsne, replace=False)

    xrd_sub = xrd_embs[idx]
    struc_sub = struc_embs[idx]
    combined = np.concatenate([xrd_sub, struc_sub], axis=0)  # (2*n, 256)

    print(f"Running t-SNE on {2 * n_tsne} points...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    emb_2d = tsne.fit_transform(combined)
    xrd_2d = emb_2d[:n_tsne]
    struc_2d = emb_2d[n_tsne:]

    # Crystal system labels
    crystal_systems = classify_crystal_system(lattices[idx])
    system_names = ['Cubic', 'Hexagonal', 'Trigonal', 'Tetragonal',
                    'Orthorhombic', 'Monoclinic', 'Triclinic']
    colors_map = {s: c for s, c in zip(system_names,
                  ['#E53935', '#FF9800', '#FDD835', '#4CAF50',
                   '#2196F3', '#7B1FA2', '#607D8B'])}

    # 3a. t-SNE colored by crystal system
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for sys_name in system_names:
        mask = [i for i, s in enumerate(crystal_systems) if s == sys_name]
        if not mask:
            continue
        c = colors_map[sys_name]
        axes[0].scatter(xrd_2d[mask, 0], xrd_2d[mask, 1],
                       c=c, s=8, alpha=0.6, label=sys_name)
        axes[1].scatter(struc_2d[mask, 0], struc_2d[mask, 1],
                       c=c, s=8, alpha=0.6, label=sys_name)

    axes[0].set_title('XRD Embeddings')
    axes[1].set_title('Structure Embeddings')
    for ax in axes:
        ax.legend(fontsize=7, markerscale=2, loc='best')
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('t-SNE by Crystal System (test set)', fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, 'tsne_crystal_system.png'), dpi=150)
    plt.close(fig)

    # 3b. t-SNE with XRD-structure pairs connected by lines
    sub_ranks = self_ranks[idx]
    fig, ax = plt.subplots(figsize=(10, 8))

    # Color pairs by self-retrieval rank
    rank_colors = np.where(sub_ranks == 1, 0,
                  np.where(sub_ranks <= 5, 1,
                  np.where(sub_ranks <= 20, 2, 3)))
    cmap_labels = ['Hit@1', 'Hit@2-5', 'Hit@6-20', 'Miss']
    cmap_colors = ['#4CAF50', '#FF9800', '#F44336', '#9E9E9E']

    # Draw connecting lines (sample a subset for clarity)
    n_lines = min(300, n_tsne)
    line_idx = rng.choice(n_tsne, n_lines, replace=False)
    for i in line_idx:
        c = cmap_colors[rank_colors[i]]
        ax.plot([xrd_2d[i, 0], struc_2d[i, 0]],
                [xrd_2d[i, 1], struc_2d[i, 1]],
                color=c, alpha=0.15, linewidth=0.5)

    # Plot points
    ax.scatter(xrd_2d[:, 0], xrd_2d[:, 1], c='#2196F3', s=6, alpha=0.5, label='XRD', marker='o')
    ax.scatter(struc_2d[:, 0], struc_2d[:, 1], c='#E53935', s=6, alpha=0.5, label='Structure', marker='^')

    # Legend for line colors
    for label, color in zip(cmap_labels, cmap_colors):
        count = np.sum(rank_colors == cmap_labels.index(label))
        ax.plot([], [], color=color, linewidth=2,
                label=f'{label} ({count}/{n_tsne}, {count/n_tsne:.1%})')

    ax.legend(fontsize=9, markerscale=2, loc='best')
    ax.set_title(f't-SNE: XRD↔Structure Pairs (N={n_tsne})', fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, 'tsne_pairs.png'), dpi=150)
    plt.close(fig)

    # 3c. t-SNE colored by top-1 similarity
    fig, ax = plt.subplots(figsize=(10, 8))
    sub_sims = top1_sims[idx]
    sc = ax.scatter(xrd_2d[:, 0], xrd_2d[:, 1], c=sub_sims, cmap='RdYlGn',
                    s=10, alpha=0.7, vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax, label='Top-1 Similarity')
    ax.set_title('XRD Embeddings colored by Top-1 Retrieval Similarity')
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, 'tsne_sim_heatmap.png'), dpi=150)
    plt.close(fig)

    # --- 4. Summary stats ---
    summary = {
        'num_samples': N,
        'self_hit_at_k': {str(k): float(hr) for k, hr in zip(ks, hit_rates)},
        'top1_sim_mean': float(np.mean(top1_sims)),
        'top1_sim_std': float(np.std(top1_sims)),
        'top1_sim_median': float(np.median(top1_sims)),
        'self_rank_mean': float(np.mean(np.minimum(self_ranks, 21))),
    }
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary:")
    print(f"  Top-1 sim: {summary['top1_sim_mean']:.4f} ± {summary['top1_sim_std']:.4f}")
    print(f"  Self-rank mean: {summary['self_rank_mean']:.2f}")
    print(f"\nAll outputs saved to {args.output_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--db_path', type=str, default='retrieval_db/test')
    parser.add_argument('--output_dir', type=str, default='retrieval_analysis')
    parser.add_argument('--n_tsne', type=int, default=2000)
    args = parser.parse_args()
    main(args)

