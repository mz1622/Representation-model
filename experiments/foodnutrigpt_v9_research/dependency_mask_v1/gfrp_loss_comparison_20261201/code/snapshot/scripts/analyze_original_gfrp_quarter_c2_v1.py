"""Compare original-loss training with the additional .25 second-FOOD objective."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


def read_json(path):
    for attempt in range(4):
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            if attempt == 3:
                raise
            time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime-root', 'project-root', 'training-dir', 'output-dir', 'report-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    root = args.runtime_root
    source = root / 'training_source_v1'
    sys.path[:0] = [str(source / 'src'), str(source / 'scripts')]
    from analyze_gfrp_training_routes_v1 import load_inputs, score_embedding, CATEGORIES
    from foodcomp.dependency_mask_analysis_v1 import load_dependency_model, extract_food_embeddings
    from foodcomp.dependency_mask_v1 import DependencyMaskPolicy
    from foodcomp.research_dependency_mask_v1 import predict_transformer, score_profile_axis_macro
    from foodcomp.research_r0 import digest, write_json

    while True:
        plan = read_json(args.training_dir / 'manifest.json')
        if plan['status'] == 'complete':
            break
        if plan['status'] == 'failed':
            raise RuntimeError(plan.get('error', 'Training failed'))
        if not args.wait:
            raise ValueError('Full 20 epochs must finish before comparison')
        time.sleep(15)
    expected_weights = {'gep1': .5, 'gep2': .5, 'gepc1': .25, 'gepc2': .25}
    if plan['loss_weights'] != expected_weights or not plan['shared_gepc_head']:
        raise ValueError('Loss or head sharing differs from requested protocol')
    history = pd.read_csv(args.training_dir / 'history.csv')
    if history.epoch.tolist() != list(range(1, 21)):
        raise ValueError('Expected all 20 epochs')
    formula = .5 * history.train_first_loss + .5 * history.train_second_loss + .25 * history.train_mvc_loss + .25 * history.train_mvc2_loss
    formula_error = float(np.abs(formula - history.train_total_loss).max())
    if formula_error > 1e-6:
        raise ValueError('Loss reduction was not the requested literal weighted sum')
    chosen = history.loc[history.validation_macro_scaled_log_mae.idxmin()]
    epoch = int(chosen.epoch)
    if epoch != plan['best_epoch']:
        raise ValueError('Checkpoint not selected by internal GEP MAE')
    path = args.training_dir / 'mvc_best_validation.pt'
    if digest(path) != plan['best_checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    args.data_dir = root / 'rebuilt/development/v5'
    args.frozen_data_dir = root / 'rebuilt/data/processed/global_foodnutrigpt_balanced_source_category_split_v5'
    args.split_path = root / 'rebuilt/data/splits/global_foodnutrigpt_balanced_source_category_split_v5/splits.json'
    args.policy_manifest = root / 'verified/dependency_mask/manifest.json'
    args.reference_dir = args.project_root / 'paper/results/umap_shared_10_002_20261120'
    args.cuda_memory_fraction = .3
    data, jobs, cohort, rows, labels, reference, device = load_inputs(args)
    original = read_json(args.project_root / 'reports/original_gfrp_reproduction_20261201_v1/results.json')
    original_second = read_json(args.project_root / 'reports/original_gfrp_second_cls_20261201_v1/results.json')
    if original['checkpoint_sha256'] != original_second['checkpoint_sha256']:
        raise ValueError('Original first/second reference checkpoints differ')
    for key in ('data_sha256', 'split_sha256', 'mask_sha256'):
        if original[key] != reference[key]:
            raise ValueError('Reference data policy differs')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.report_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    model, checkpoint, _ = load_dependency_model(path, data, args.policy_manifest, device)
    if checkpoint['loss_weights'] != expected_weights or checkpoint['checkpoint_selection_readout'] != 'gep2':
        raise ValueError('Checkpoint provenance differs')
    silhouettes, categories = [], []
    with threadpool_limits(limits=4), torch.inference_mode():
        predictions = predict_transformer(model, data, DependencyMaskPolicy(data.axes), jobs, device, 256, True)
        metrics, per_axis, _ = score_profile_axis_macro(data, jobs, predictions)
        if len(per_axis) != 187 or len(predictions) != 209930 or predictions.profile_index.nunique() != 7452:
            raise ValueError('Incomplete external validation panel')
        if abs(per_axis.scaled_log_mae.mean() - metrics['macro_scaled_log_mae']) > 1e-12:
            raise ValueError('Macro MAE mismatch')
        if abs(per_axis.scaled_log_rmse.mean() - metrics['macro_scaled_log_rmse']) > 1e-12:
            raise ValueError('Macro RMSE mismatch')
        for forward_pass in (1, 2):
            values = extract_food_embeddings(model, data, rows, device, forward_pass=forward_pass)
            if values.shape != (1634, 192):
                raise ValueError('Representation cohort differs')
            np.save(args.output_dir / f'food{forward_pass}_192d.npy', values)
            score, per_category = score_embedding(values, labels)
            silhouettes.append({'food_pass': forward_pass, 'silhouette': score})
            categories.extend({'food_pass': forward_pass, 'category': name, 'silhouette': float(value)}
                for (name, _), value in zip(CATEGORIES, per_category))
    if plan['parameter_count'] != 1926667 or sum(p.numel() for p in model.parameters()) != 1926667:
        raise ValueError('Parameter count differs from original architecture')
    predictions.to_parquet(args.output_dir / 'gep2_predictions.parquet', index=False)
    per_axis.drop(columns='raw_mae').to_csv(args.report_dir / 'axis_metrics.csv', index=False)
    pd.DataFrame(silhouettes).to_csv(args.report_dir / 'cls_silhouettes.csv', index=False)
    pd.DataFrame(categories).to_csv(args.report_dir / 'category_silhouettes.csv', index=False)
    baseline = {'method': 'original C1', 'epoch': original['best_epoch'],
        'internal_gep_mae': original['internal_validation_mae'], 'mae': original['retrained']['mae'],
        'rmse': original['retrained']['rmse'], 'cls1': original['retrained']['silhouette'],
        'cls2': original_second['second_cls_silhouette']}
    current = {'method': 'C1 plus C2, quarter weights', 'epoch': epoch,
        'internal_gep_mae': float(chosen.validation_macro_scaled_log_mae),
        'mae': metrics['macro_scaled_log_mae'], 'rmse': metrics['macro_scaled_log_rmse'],
        'cls1': silhouettes[0]['silhouette'], 'cls2': silhouettes[1]['silhouette']}
    pd.DataFrame([baseline, current]).to_csv(args.report_dir / 'comparison.csv', index=False)
    verification = {'literal_loss_formula_max_error': formula_error,
        'all_20_epoch_checkpoints_retained': all((args.training_dir / f'epoch_{i:03d}.pt').is_file() for i in range(1,21)),
        'same_checkpoint_for_gep_and_both_cls': True, 'same_shared_head_parameter_count': True}
    result = {'status': 'complete', 'checkpoint': str(path), 'checkpoint_sha256': digest(path),
        'parent_checkpoint_sha256': plan['parent_checkpoint_sha256'], 'loss_weights': expected_weights,
        'epochs_trained': 20, 'selection': 'lowest internal validation GEP2 macro MAE',
        'baseline': baseline, 'current': current, 'verification': verification,
        'external_profiles': 7452, 'external_jobs': 209930, 'external_axes': 187,
        'representation_profiles': 1634, 'representation_dimensions': 192,
        'silhouette_definition': 'mean six category-versus-rest cosine silhouettes',
        'data_sha256': reference['data_sha256'], 'split_sha256': reference['split_sha256'],
        'mask_sha256': reference['mask_sha256'], 'cohort_sha256': reference['profile_rows_sha256']}
    write_json(args.report_dir / 'results.json', result)
    write_json(args.output_dir / 'manifest.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
