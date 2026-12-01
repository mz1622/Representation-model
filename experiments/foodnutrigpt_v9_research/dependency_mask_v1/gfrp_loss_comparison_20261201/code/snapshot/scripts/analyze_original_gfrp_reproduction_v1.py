"""Compare a completed original-loss retraining with its recovered reference."""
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
        manifest = read_json(args.training_dir / 'manifest.json')
        if manifest['status'] == 'complete':
            break
        if manifest['status'] == 'failed':
            raise RuntimeError(manifest.get('error', 'Training failed'))
        if not args.wait:
            raise ValueError('Full 20-epoch training has not finished')
        time.sleep(15)
    history = pd.read_csv(args.training_dir / 'history.csv')
    if history.epoch.tolist() != list(range(1, 21)):
        raise ValueError('Expected all 20 epochs, without early stopping')
    chosen = history.loc[history.validation_macro_scaled_log_mae.idxmin()]
    epoch = int(chosen.epoch)
    if epoch != manifest['best_epoch'] or manifest['loss_weights'] != {'gep1': .5, 'gep2': .5, 'gepc1': .25}:
        raise ValueError('Loss or checkpoint selection differs from requested protocol')
    path = args.training_dir / 'mvc_best_validation.pt'
    if digest(path) != manifest['best_checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    reference_path = root / 'verified/gfrp/mvc_best_validation.pt'
    if digest(reference_path) != 'd39a1463a77a30f7aba8e8aade1bb1d7c4f16639663c3bd5e947e646dfbb222f':
        raise ValueError('Wrong original GFRP reference')
    args.data_dir = root / 'rebuilt/development/v5'
    args.frozen_data_dir = root / 'rebuilt/data/processed/global_foodnutrigpt_balanced_source_category_split_v5'
    args.split_path = root / 'rebuilt/data/splits/global_foodnutrigpt_balanced_source_category_split_v5/splits.json'
    args.policy_manifest = root / 'verified/dependency_mask/manifest.json'
    args.reference_dir = args.project_root / 'paper/results/umap_shared_10_002_20261120'
    args.cuda_memory_fraction = .3
    data, jobs, cohort, rows, labels, reference, device = load_inputs(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.report_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    model, checkpoint, _ = load_dependency_model(path, data, args.policy_manifest, device)
    old = torch.load(reference_path, map_location='cpu', weights_only=False)
    if old['state_dict'].keys() != checkpoint['state_dict'].keys():
        raise ValueError('Architecture parameters differ from original reference')
    weight_rows = []
    for name, value in checkpoint['state_dict'].items():
        before = old['state_dict'][name]
        weight_rows.append({'name': name, 'elements': value.numel(),
            'bitwise_equal': torch.equal(value, before),
            'max_absolute_difference': float((value - before).abs().max())})
    with threadpool_limits(limits=4), torch.inference_mode():
        predictions = predict_transformer(model, data, DependencyMaskPolicy(data.axes), jobs, device, 256, True)
        metrics, per_axis, _ = score_profile_axis_macro(data, jobs, predictions)
        if len(per_axis) != 187 or len(predictions) != 209930 or predictions.profile_index.nunique() != 7452:
            raise ValueError('External panel differs')
        if abs(per_axis.scaled_log_mae.mean() - metrics['macro_scaled_log_mae']) > 1e-12:
            raise ValueError('Macro MAE mismatch')
        if abs(per_axis.scaled_log_rmse.mean() - metrics['macro_scaled_log_rmse']) > 1e-12:
            raise ValueError('Macro RMSE mismatch')
        values = extract_food_embeddings(model, data, rows, device, forward_pass=1)
        score, category_scores = score_embedding(values, labels)
    original_values = np.load(root / 'analysis_reference_v1/gfrp1_192d.npy')
    if values.shape != (1634, 192) or original_values.shape != values.shape:
        raise ValueError('Representation cohort mismatch')
    expected = {'mae': .27070298298491124, 'rmse': .511879757023242,
        'silhouette': .11108665894995319, 'epoch': 10}
    current = {'mae': metrics['macro_scaled_log_mae'], 'rmse': metrics['macro_scaled_log_rmse'],
        'silhouette': score, 'epoch': epoch}
    tolerance = 1e-6
    errors = {key: abs(current[key] - expected[key]) for key in ('mae', 'rmse', 'silhouette')}
    verification = {'all_checkpoint_tensors_bitwise_equal': all(r['bitwise_equal'] for r in weight_rows),
        'checkpoint_tensor_max_absolute_difference': max(r['max_absolute_difference'] for r in weight_rows),
        'first_cls_arrays_bitwise_equal': np.array_equal(values, original_values),
        'first_cls_max_absolute_difference': float(np.abs(values - original_values).max()),
        'metric_absolute_differences': errors, 'tolerance': tolerance,
        'metrics_reproduced_within_tolerance': max(errors.values()) < tolerance,
        'same_selected_epoch': epoch == expected['epoch']}
    predictions.to_parquet(args.output_dir / 'gep2_predictions.parquet', index=False)
    per_axis.drop(columns='raw_mae').to_csv(args.report_dir / 'axis_metrics.csv', index=False)
    np.save(args.output_dir / 'food1_192d.npy', values)
    pd.DataFrame(weight_rows).to_csv(args.report_dir / 'checkpoint_tensor_comparison.csv', index=False)
    pd.DataFrame([{'method': 'Original GFRP reference', **expected},
                  {'method': 'Original-loss retraining', **current}]).to_csv(args.report_dir / 'comparison.csv', index=False)
    pd.DataFrame([{'category': name, 'silhouette': float(value)} for (name, _), value in zip(CATEGORIES, category_scores)]).to_csv(
        args.report_dir / 'category_silhouettes.csv', index=False)
    if digest(path) != manifest['best_checkpoint_sha256']:
        raise ValueError('Checkpoint changed during evaluation')
    result = {'status': 'complete', 'checkpoint': str(path), 'checkpoint_sha256': digest(path),
        'parent_checkpoint_sha256': manifest['parent_checkpoint_sha256'],
        'loss_weights': manifest['loss_weights'], 'epochs_trained': 20,
        'selection': 'lowest internal validation second-pass GEP macro MAE',
        'best_epoch': epoch, 'internal_validation_mae': float(chosen.validation_macro_scaled_log_mae),
        'external_readout': 'second-pass target-token GEP', 'external_profiles': 7452,
        'external_jobs': 209930, 'external_axes': 187, 'silhouette_pass': 1,
        'silhouette_profiles': 1634, 'silhouette_dimensions': 192,
        'silhouette_definition': 'mean of six category-versus-rest cosine silhouettes',
        'reference': expected, 'retrained': current, 'verification': verification,
        'data_sha256': reference['data_sha256'], 'split_sha256': reference['split_sha256'],
        'mask_sha256': reference['mask_sha256'], 'cohort_sha256': reference['profile_rows_sha256']}
    write_json(args.report_dir / 'results.json', result)
    write_json(args.output_dir / 'manifest.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
