"""Build matched UMAP layouts from local embeddings or render published coordinates."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

CATEGORIES = [('Grains & starchy staples', '#4477AA'),
              ('Vegetables, legumes & nuts', '#228833'),
              ('Fruit & juices', '#CCBB44'), ('Meat, fish & eggs', '#EE6677'),
              ('Dairy & milk', '#66CCEE'), ('Sugars & fats', '#AA3377')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def panel(ax, points, entry):
    # Identical display order for every panel, without ordering by category.
    order = np.random.default_rng(20261201).permutation(len(points))
    colors = dict(CATEGORIES)
    xy = points[['umap_1', 'umap_2']].to_numpy()[order]
    ax.scatter(xy[:, 0], xy[:, 1], c=[colors[x] for x in points.category.to_numpy()[order]],
               s=6, alpha=.78, linewidths=0, rasterized=True)
    ax.set_title(entry['label'] + '\n192D cosine silhouette = ' + f"{entry['silhouette']:.4f}", fontsize=11, pad=10)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('UMAP 1', fontsize=9)
    ax.set_ylabel('UMAP 2', fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def render(directory, destination):
    destination.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(directory / 'umap_coordinates.csv.gz')
    meta = json.loads((directory / 'umap_manifest.json').read_text())
    entries = meta['representations']
    counts = meta['category_counts']
    handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5,
                     label=f'{name} ({counts[name]:,})') for name, color in CATEGORIES]
    groups = [('umap_loss_comparison', ['original_first', 'original_second', 'c2_first', 'c2_second'], (2, 2), (11, 10)),
              ('umap_controls', ['pca', 'random'], (1, 2), (11, 5.5))]
    for filename, keys, shape, size in groups:
        fig, axes = plt.subplots(*shape, figsize=size, squeeze=False, facecolor='white')
        for index, (ax, key) in enumerate(zip(axes.flat, keys)):
            part = points[points.representation.eq(key)].sort_values('point_id')
            panel(ax, part, entries[key])
            ax.text(-.09, 1.05, chr(65 + index), transform=ax.transAxes, fontsize=14, fontweight='bold')
        fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=9,
                   bbox_to_anchor=(.5, .025), columnspacing=1.4)
        fig.text(.5, .008, '1,634 matched profiles | UMAP neighbours = 10, minimum distance = 0.02',
                 ha='center', fontsize=8, color='#555555')
        fig.subplots_adjust(left=.065, right=.98, top=.92, bottom=.14 if shape[0] == 2 else .22,
                            hspace=.32, wspace=.2)
        for extension in ('png', 'svg'):
            target = destination / f'{filename}.{extension}'
            fig.savefig(target, dpi=300, bbox_inches='tight')
            if extension == 'svg':
                target.write_text('\n'.join(line.rstrip() for line in target.read_text(encoding='utf-8').splitlines()) + '\n', encoding='utf-8')
        plt.close(fig)
    for key in ('original_first', 'original_second', 'c2_first', 'c2_second'):
        fig, ax = plt.subplots(figsize=(7.2, 5.6), facecolor='white')
        panel(ax, points[points.representation.eq(key)].sort_values('point_id'), entries[key])
        fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=8)
        fig.subplots_adjust(left=.08, right=.97, top=.86, bottom=.19)
        fig.savefig(destination / f'umap_{key}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
    keys = ['original_first', 'original_second', 'c2_first', 'c2_second', 'pca', 'random']
    names = [entries[k]['label'].replace('\n', ' ') for k in keys]
    values = [entries[k]['silhouette'] for k in keys]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.barh(names, values, color=['#4477AA', '#4477AA', '#228833', '#228833', '#999999', '#CCCCCC'])
    ax.invert_yaxis()
    for bar, value in zip(bars, values):
        ax.text(value + .0015, bar.get_y() + bar.get_height()/2, f'{value:.4f}', va='center', fontsize=9)
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_xlabel('Mean category-versus-rest cosine silhouette (192D)')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(destination / 'silhouette_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--render-only', type=Path)
    parser.add_argument('--inputs', type=Path, help='Local-only JSON with embedding paths and cohort path')
    parser.add_argument('--reference-manifest', type=Path)
    args = parser.parse_args()
    if args.render_only:
        render(args.render_only, args.output_dir)
        return
    import umap
    from sklearn.metrics import silhouette_score
    inputs = json.loads(args.inputs.read_text())
    reference = json.loads(args.reference_manifest.read_text())
    if umap.__version__ != reference['umap_version']:
        raise ValueError('UMAP version differs from the frozen comparison')
    cohort = pd.read_csv(inputs['cohort'])
    rows = cohort.profile_index.to_numpy(dtype=np.int64)
    row_hash = hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()
    if len(rows) != 1634 or row_hash != reference['profile_rows_sha256']:
        raise ValueError('Frozen representation cohort differs')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    labels = cohort.category.to_numpy()
    entries, all_points = {}, []
    with threadpool_limits(limits=4):
        for key, entry in inputs['representations'].items():
            values = np.load(entry['path'])
            if values.shape != (1634, 192) or not np.isfinite(values).all():
                raise ValueError('Invalid embedding matrix: ' + key)
            scores = [silhouette_score(values, labels == name, metric='cosine') for name, _ in CATEGORIES]
            score = float(np.mean(scores))
            if abs(score - entry['expected_silhouette']) > 2e-6:
                raise ValueError('192D silhouette differs: ' + key)
            normalized = (values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)).astype(np.float32)
            xy = umap.UMAP(**reference['umap']).fit_transform(normalized).astype(np.float32)
            entries[key] = {'label': entry['label'], 'silhouette': entry['expected_silhouette'],
                'recomputed_silhouette': score, 'embedding_sha256': sha(entry['path'])}
            all_points.append(pd.DataFrame({'representation': key, 'point_id': np.arange(1, len(rows)+1),
                                           'category': labels, 'umap_1': xy[:, 0], 'umap_2': xy[:, 1]}))
            print(key + ': complete', flush=True)
    pd.concat(all_points, ignore_index=True).to_csv(args.output_dir / 'umap_coordinates.csv.gz', index=False)
    manifest = {'status': 'complete', 'profiles': 1634, 'dimensions': 192,
        'category_counts': pd.Series(labels).value_counts().to_dict(), 'cohort_sha256': row_hash,
        'umap': reference['umap'], 'umap_version': umap.__version__,
        'preprocessing': 'per-profile L2 normalization of the 192D representation',
        'labels_used_for_umap_fitting': False, 'coordinates_fit_separately_per_representation': True,
        'silhouette_space': 'original 192D, cosine distance, mean six binary category-versus-rest scores',
        'representations': entries, 'data_sha256': reference['data_sha256'],
        'split_sha256': reference['split_sha256'], 'mask_sha256': reference['mask_sha256']}
    (args.output_dir / 'umap_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    render(args.output_dir, args.output_dir / 'figures')


if __name__ == '__main__':
    main()
