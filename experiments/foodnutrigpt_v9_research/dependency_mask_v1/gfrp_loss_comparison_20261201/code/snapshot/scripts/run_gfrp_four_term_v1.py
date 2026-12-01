#!/usr/bin/env python3
"""Train T1 + T2 + .5 C1 + .5 C2 from the exact original V5 checkpoint."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from foodcomp.dependency_mask_v1 import DependencyMaskPolicy, VERSION as MASK_VERSION
from foodcomp.research_dependency_mask_v1 import (
    FoodPromptSecondPassGfrpTransformer, axis_balanced_loss, dependency_tasks,
    masked_axis_batch, score_profile_axis_macro,
)
from foodcomp.research_no_foodname_v1 import Config, numeric_only_training_view, inverse_values
from foodcomp.research_r0 import ResearchData, digest, write_json
from run_balanced_dependency_gfrp_second_pass_v1 import load_parent, cpu_state, MVC_KEYS, predict_gfrp_head

VERSION = 'gfrp_four_term_v1'
PARENT_SHA = 'a6e538cd0569e757b6583a93eee191482ca31515a79f434a935755b434316a39'
FROZEN_SPLIT_SHA = '0693e1202767c2faa884dda88b64d75f26e96e5bd627afe9254379040cda7f87'
ROUTES = {'four_term': ('four_term',)}
LOSS_WEIGHTS = {'gep1': 1.0, 'gep2': 1.0, 'gepc1': 0.5, 'gepc2': 0.5}


class RoutedGfrpModel(FoodPromptSecondPassGfrpTransformer):
    readout_pass = 2

    def forward(self, axis, value, padding, target_axis, target_padding):
        if self.readout_pass == 1:
            _, food, _ = self.forward_details(axis, value, padding, target_axis, target_padding)
            return self.mvc_from_food(food, target_axis, target_padding)
        return super().forward(axis, value, padding, target_axis, target_padding)


def objective_outputs(model, packed, mode):
    """First-pass prompts are always detached before a second execution."""
    if mode != 'four_term':
        raise ValueError(f'Unknown objective: {mode}')
    target_axis, target_padding = packed[3], packed[4]
    first, food, _ = model.forward_details(*packed)
    second, second_food, _ = model.forward_details_with_food_prompt(*packed, food.detach())
    return {'gep1': first, 'gep2': second,
            'gepc1': model.mvc_from_food(food, target_axis, target_padding),
            'gepc2': model.mvc_from_food(second_food, target_axis, target_padding)}


def combine_losses(losses, mode):
    if mode != 'four_term' or set(losses) != set(LOSS_WEIGHTS):
        raise ValueError('Four named losses are required')
    return sum(LOSS_WEIGHTS[name] * losses[name] for name in LOSS_WEIGHTS)


@torch.inference_mode()
def predict_second_heads(model, data, policy, jobs, device, batch_size):
    """Evaluate both second-pass heads in the same two-pass execution."""
    pieces = {'gep2': [], 'gepc2': []}
    model.eval()
    for start in range(0, len(jobs), batch_size):
        part = jobs.iloc[start:start + batch_size]
        rows = part.profile_index.to_numpy(dtype=np.int64)
        axes = part.axis_index.to_numpy(dtype=np.int64)
        packed = masked_axis_batch(data, rows, axes, policy, device)
        _, gep2, gepc2, *_ = model.forward_prompt_mvc_details(*packed)
        for name, values in (('gep2', gep2), ('gepc2', gepc2)):
            raw = inverse_values(values[:, 0].cpu().numpy(), data.scale[axes])
            pieces[name].append(pd.DataFrame({'profile_index': rows, 'axis_index': axes, 'prediction': raw}))
    return {name: pd.concat(parts, ignore_index=True) for name, parts in pieces.items()}


def balanced_draws(rng, pools, active, count):
    quotient, remainder = divmod(count, len(active))
    selected = []
    for index, axis in enumerate(active):
        draws = quotient + (index < remainder)
        pool = pools[int(axis)]
        selected.append(rng.choice(pool, draws, replace=draws > len(pool)))
    return rng.permutation(np.concatenate(selected))


def save_checkpoint(path, model, config, parent, parent_sha, route, phase, mode, epoch, metrics, immediate_parent_sha):
    first = mode == 'gfrp1_only'
    torch.save({
        'version': VERSION, 'stage': 'mvc' if first else 'gfrp_second_pass',
        'route': route, 'phase': phase, 'objective': mode,
        'gfrp_food_pass': 1 if first else 2, 'prediction_readout': 'gfrp',
        'official_inference_pass': 'first' if first else 'second',
        'mvc_inference_used': True, 'completed_epoch': epoch,
        'parent_stage': 'v5', 'parent_checkpoint_sha256': parent_sha,
        'immediate_parent_checkpoint_sha256': immediate_parent_sha,
        'supervised_food_passes': [1, 2],
        'gfrp_head_shared_between_passes': True,
        'target_token_loss_used': True,
        'loss_weights': LOSS_WEIGHTS,
        'loss_reduction': 'literal weighted sum, no division by coefficient sum',
        'loss_type': 'axis-balanced normalized-log MAE',
        'checkpoint_selection_readout': 'gepc2',
        'data_sha256': parent['data_sha256'],
        'split_sha256': FROZEN_SPLIT_SHA,
        'mask_policy_version': MASK_VERSION,
        'mask_policy_sha256': parent['mask_policy_sha256'],
        'food_name_model_input': False, 'source_model_input': False,
        'family_label_model_input': False, 'legacy_mask_family_used_for_masking': False,
        'config': asdict(config), 'validation_metrics': metrics, 'state_dict': cpu_state(model),
    }, path)


def run_phase(args, model, config, parent, data, policy, jobs, tasks, phase_dir, route, phase, mode, immediate_sha):
    phase_dir.mkdir(parents=True, exist_ok=False)
    model.readout_pass = 1 if mode == 'gfrp1_only' else 2
    # Every 20-epoch stage gets a fresh optimizer. Route 2 stage 2 retains
    # the full final stage-1 model, including its trained GFRP decoder.
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    device = next(model.parameters()).device
    task_rows, task_axes = tasks
    full_totals = np.bincount(task_axes, minlength=len(data.axes))
    active = np.flatnonzero(full_totals)
    pools = {int(a): np.flatnonzero(task_axes == a) for a in active}
    rng = np.random.default_rng(config.seed + 2)
    count = min(args.tasks_per_epoch, len(task_rows))
    history = []
    best_score = math.inf
    started = time.monotonic()
    manifest = {
        'status': 'running', 'version': VERSION, 'route': route, 'phase': phase,
        'objective': mode, 'epochs': config.epochs,
        'original_parent_checkpoint_sha256': PARENT_SHA,
        'immediate_parent_checkpoint_sha256': immediate_sha,
        'data_sha256': parent['data_sha256'],
        'split_sha256': data.manifest['input_hashes']['splits.json'],
        'policy_sha256': parent['mask_policy_sha256'],
        'config': asdict(config), 'tasks_per_epoch': count,
        'food_name_model_input': False, 'source_model_input': False,
        'family_label_model_input': False, 'distillation': False, 'single_model': True, 'cce_used': False,
        'loss_weights': LOSS_WEIGHTS,
        'supervised_food_passes': [1, 2],
        'gfrp_head_shared_between_passes': True,
        'target_token_loss_used': True,
        'loss_reduction': 'literal weighted sum, no division by coefficient sum',
        'loss_type': 'axis-balanced normalized-log MAE',
        'reset_optimizer_at_phase_start': True,
        'checkpoint_selection': 'lowest internal validation GEPC2 macro scaled-log MAE; all final readouts use this same checkpoint',
        'test_used_for_selection': False, 'prompt_detached': True,
    }
    write_json(phase_dir / 'manifest.json', manifest)
    try:
        for epoch in range(1, config.epochs + 1):
            model.train()
            order = balanced_draws(rng, pools, active, count)
            totals = torch.as_tensor(np.bincount(task_axes[order], minlength=len(data.axes)), device=device).float().clamp_min(1)
            running = {}
            epoch_start = time.monotonic()
            for start in range(0, len(order), config.batch_size):
                chosen = order[start:start + config.batch_size]
                packed = masked_axis_batch(data, task_rows[chosen], task_axes[chosen], policy, device, with_targets=True)
                optimizer.zero_grad(set_to_none=True)
                outputs = objective_outputs(model, packed[:5], mode)
                losses = {name: axis_balanced_loss(pred[:, 0], packed[5][:, 0], packed[3][:, 0], totals,
                                                  len(active), len(order), len(chosen))
                          for name, pred in outputs.items()}
                loss = combine_losses(losses, mode)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                for name, item in {**losses, 'total': loss}.items():
                    running[name] = running.get(name, 0.0) + float(item.detach()) * len(chosen)
            predictions = predict_second_heads(model, data, policy, jobs, device, args.eval_batch_size)
            scores, axis_scores = {}, {}
            for name in ('gep2', 'gepc2'):
                scores[name], axis_scores[name], _ = score_profile_axis_macro(data, jobs, predictions[name])
                if scores[name]['axes'] != 187 or scores[name]['jobs'] != len(jobs):
                    raise ValueError('Incomplete validation panel')
            metrics = scores['gepc2']
            history.append({'epoch': epoch, 'epoch_seconds': time.monotonic() - epoch_start,
                            **{f'train_{key}': value / len(order) for key, value in running.items()},
                            **{f'validation_{head}_{key}': value for head, values in scores.items() for key, value in values.items()}})
            pd.DataFrame(history).to_csv(phase_dir / 'history.csv', index=False)
            save_checkpoint(phase_dir / 'latest.pt', model, config, parent, PARENT_SHA, route, phase, mode, epoch, metrics, immediate_sha)
            if metrics['macro_scaled_log_mae'] < best_score:
                best_score = metrics['macro_scaled_log_mae']
                manifest.update(best_epoch=epoch, best_validation_metrics=metrics, best_validation_second_heads=scores)
                save_checkpoint(phase_dir / 'best_validation.pt', model, config, parent, PARENT_SHA, route, phase, mode, epoch, metrics, immediate_sha)
                for name in ('gep2', 'gepc2'):
                    predictions[name].to_parquet(phase_dir / f'best_validation_{name}_predictions.parquet', index=False)
                    axis_scores[name].to_csv(phase_dir / f'best_validation_{name}_axis_metrics.csv', index=False)
            print(f'four-term epoch {epoch}/{config.epochs} completed', flush=True)
        save_checkpoint(phase_dir / 'final.pt', model, config, parent, PARENT_SHA, route, phase, mode, config.epochs, metrics, immediate_sha)
        manifest.update(status='complete', final_validation_metrics=metrics, final_validation_second_heads=scores, elapsed_seconds=time.monotonic() - started,
                        best_checkpoint_sha256=digest(phase_dir / 'best_validation.pt'), final_checkpoint_sha256=digest(phase_dir / 'final.pt'))
        write_json(phase_dir / 'manifest.json', manifest)
        return manifest
    except Exception as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        write_json(phase_dir / 'manifest.json', manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-dir', 'policy-manifest', 'parent-checkpoint', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--tasks-per-epoch', type=int, default=337048)
    parser.add_argument('--eval-batch-size', type=int, default=512)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    parser.add_argument('--cuda-memory-fraction', type=float, default=.65)
    args = parser.parse_args()
    if args.epochs != 20:
        raise ValueError('The authorized protocol requires 20 epochs in each stage')
    if min(args.tasks_per_epoch, args.eval_batch_size) < 1 or not 0 < args.cuda_memory_fraction <= 1:
        raise ValueError('Invalid runtime configuration')
    if digest(args.parent_checkpoint) != PARENT_SHA:
        raise ValueError('Expected the exact original epoch-20 formal V5 checkpoint')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    parent = load_parent(args.parent_checkpoint, args.data_dir, args.policy_manifest)
    # ResearchData verifies the full artifact hashes. A manifest or filename
    # alone is insufficient evidence of successful deleted-data recovery.
    data = numeric_only_training_view(ResearchData(args.data_dir, 'quarantined'))
    if data.manifest['input_hashes']['splits.json'] != FROZEN_SPLIT_SHA:
        raise ValueError('The split differs from the original frozen V5 protocol')
    policy = DependencyMaskPolicy(data.axes)
    jobs = data.jobs.sort_values(['profile_index', 'axis_index']).reset_index(drop=True)
    if jobs.axis_index.nunique() != 187 or len(jobs) != 210326 or len(data.axes) != 229:
        raise ValueError('This is not the frozen balanced V5 development panel')
    config = replace(Config(**parent['config']), epochs=20, learning_rate=1e-4)
    torch.set_num_threads(config.n_jobs)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    tasks = dependency_tasks(data, data.train)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan = {'status': 'running', 'version': VERSION, 'routes': ROUTES,
            'created_utc': datetime.now(timezone.utc).isoformat(), 'parent_sha256': PARENT_SHA,
            'data_sha256': parent['data_sha256'], 'test_used': False,
            'split_sha256': data.manifest['input_hashes']['splits.json'],
            'trainer_sha256': digest(Path(__file__)), 'stages': []}
    source_files = [Path(__file__), ROOT / 'src/foodcomp/research_dependency_mask_v1.py',
                    ROOT / 'src/foodcomp/research_no_foodname_v1.py', ROOT / 'src/foodcomp/research_no_foodname_v7.py',
                    ROOT / 'src/foodcomp/research_no_foodname_v16.py', ROOT / 'src/foodcomp/dependency_mask_v1.py',
                    ROOT / 'src/foodcomp/research_r0.py', Path(__file__).with_name('run_balanced_dependency_gfrp_second_pass_v1.py')]
    plan['code_sha256'] = {str(path.relative_to(ROOT)):digest(path) for path in source_files}
    for path in source_files:
        destination = args.output_dir / 'source_snapshot' / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    write_json(args.output_dir / 'manifest.json', plan)
    try:
        initial_head = None
        for route, modes in ROUTES.items():
            random.seed(config.seed)
            np.random.seed(config.seed)
            torch.manual_seed(config.seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(config.seed)
            model = RoutedGfrpModel(len(data.axes), config)
            mismatch = model.load_state_dict(parent['state_dict'], strict=False)
            if mismatch.unexpected_keys or set(mismatch.missing_keys) != MVC_KEYS:
                raise ValueError(f'Unexpected parent keys: {mismatch}')
            head = {k: v.clone() for k, v in model.state_dict().items() if k in MVC_KEYS}
            if initial_head is None:
                initial_head = head
            elif not all(torch.equal(head[k], initial_head[k]) for k in head):
                raise ValueError('GFRP head initialization differs across routes')
            model.to(device)
            immediate_sha = PARENT_SHA
            for index, mode in enumerate(modes, start=1):
                stage_dir = args.output_dir / route / f'phase{index}_{mode}'
                stage = run_phase(args, model, config, parent, data, policy, jobs, tasks, stage_dir,
                                  route, index, mode, immediate_sha)
                immediate_sha = stage['final_checkpoint_sha256']
                # The in-memory model is still the FINAL epoch model. A
                # validation-selected state is never substituted between phases.
                plan['stages'].append(stage)
                write_json(args.output_dir / 'manifest.json', plan)
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        plan['status'] = 'complete'
        write_json(args.output_dir / 'manifest.json', plan)
    except Exception as error:
        plan.update(status='failed', error=f'{type(error).__name__}: {error}')
        write_json(args.output_dir / 'manifest.json', plan)
        raise


if __name__ == '__main__':
    main()
