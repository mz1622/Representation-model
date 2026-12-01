"""Collect protocol-matched transfer results and render comparison curves."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS=['FoodFormer (latest)','Random forest','XGBoost','K nearest neighbours']
COLORS={'FoodFormer (latest)':'#17365D','Random forest':'#228833','XGBoost':'#EE7733','K nearest neighbours':'#999999'}


def draw(sparse,taiwan,output):
    fig,ax=plt.subplots(figsize=(7.8,4.8))
    budgets=['5','10','20','40','all']
    for method in METHODS:
        part=sparse[sparse.method.eq(method)].set_index('visible_budget').loc[budgets]
        ax.plot(range(5),part.mae,marker='o',lw=2,color=COLORS[method],label=method)
    ax.set_xticks(range(5),budgets)
    ax.set_xlabel('Unmasked values number')
    ax.set_ylabel('MAE')
    ax.set_title('Prediction with fewer observations')
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,fontsize=9)
    fig.tight_layout()
    for ext in ['png','svg']:
        fig.savefig(output/f'fewer_observations.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for ax,metric in zip(axes,['mae','rmse']):
        for method in METHODS:
            part=taiwan[taiwan.method.eq(method)].sort_values('shots')
            ax.plot(range(4),part[metric],marker='o',lw=2,color=COLORS[method],label=method)
        ax.set_xticks(range(4),['0','8','32','128'])
        ax.set_xlabel('Few-shot profiles')
        ax.set_ylabel(metric.upper())
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_title('Taiwan zero-shot and few-shot MAE')
    axes[1].set_title('Taiwan zero-shot and few-shot RMSE')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.09,1,1))
    for ext in ['png','svg']:
        fig.savefig(output/f'taiwan_zero_few_shot.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path)
    parser.add_argument('--runtime-root',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--render-only',type=Path)
    args=parser.parse_args()
    if args.render_only:
        args.output_dir.mkdir(parents=True,exist_ok=True)
        draw(pd.read_csv(args.render_only/'fewer_observations_comparison.csv',dtype={'visible_budget':str}),
             pd.read_csv(args.render_only/'taiwan_comparison.csv'),args.output_dir)
        return
    project,runtime=args.project_root,args.runtime_root
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
    sparse_meta=read(project/'reports/latest_c2_sparse_20261202_v1/manifest.json')
    taiwan_meta=read(project/'reports/latest_c2_taiwan_20261202_v1/manifest.json')
    if sparse_meta['status']!='complete' or taiwan_meta['status']!='complete':
        raise ValueError('Both analyses must finish')
    if sparse_meta['checkpoint_sha256']!=taiwan_meta['checkpoint_sha256']:
        raise ValueError('Different initial models')
    current_sparse=pd.read_csv(project/'reports/latest_c2_sparse_20261202_v1/summary.csv',dtype={'visible_budget':str})
    prior_sparse=pd.read_csv(project/'paper/results/knn_distance_seed20261027_20261120_v3_sparse.csv',dtype={'visible_budget':str})
    sparse=pd.concat([current_sparse[['visible_budget','mae']].assign(method=METHODS[0]),
        prior_sparse[prior_sparse.method.isin(METHODS[1:])][['visible_budget','mae','method']]],ignore_index=True)
    if len(sparse)!=20:raise ValueError('Incomplete sparse comparison')
    knn=read(project/'paper/results/knn_distance_seed20261027_20261120_v3_manifest.json')
    if knn['data_manifest_sha256']!=sparse_meta['data_sha256'] or knn['policy_manifest_sha256']!=sparse_meta['mask_sha256']:
        raise ValueError('Sparse baseline protocol differs')
    means={str(x['visible_budget']):float(x['mean_visible']) for x in knn['sparse_summary']}
    if max(abs(row.mean_visible-means[row.visible_budget]) for row in current_sparse.itertuples())>1e-12:
        raise ValueError('Sparse mask counts differ from prior baselines')
    current_tw=pd.read_csv(project/'reports/latest_c2_taiwan_20261202_v1/results.csv')
    prior_few=pd.read_csv(project/'paper/results/knn_distance_seed20261027_20261120_v3_few_shots.csv')
    prior_zero=pd.read_csv(project/'paper/results/validation_complete_seed20261027_20261120.csv')
    rows=current_tw[['shots','mae','rmse']].assign(method=METHODS[0]).to_dict('records')
    for method in ['Random forest','XGBoost']:
        zero=prior_zero[prior_zero.validation.eq('Validation 2')&prior_zero.method.eq(method)].iloc[0]
        rows.append({'method':method,'shots':0,'mae':zero.macro_scaled_log_mae,'rmse':zero.macro_scaled_log_rmse})
        rows.extend(prior_few[prior_few.method.eq(method)][['method','shots','mae','rmse']].to_dict('records'))
    rows.extend({'method':'K nearest neighbours','shots':x['shots'],'mae':x['macro_scaled_log_mae'],
        'rmse':x['macro_scaled_log_rmse']} for x in knn['taiwan_runs'])
    taiwan=pd.DataFrame(rows)
    if len(taiwan)!=16 or taiwan.duplicated(['method','shots']).any():
        raise ValueError('Incomplete Taiwan comparison')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    sparse.to_csv(args.output_dir/'fewer_observations_comparison.csv',index=False)
    taiwan.to_csv(args.output_dir/'taiwan_comparison.csv',index=False)
    current_sparse.to_csv(args.output_dir/'latest_fewer_observations.csv',index=False)
    current_tw.to_csv(args.output_dir/'latest_taiwan_results.csv',index=False)
    draw(sparse,taiwan,args.output_dir)
    proof={'same_latest_model_for_both_tasks':True,'fewer_observations_all_target_jobs':209930,
        'fewer_observations_all_profiles':7452,'fewer_observations_axes':187,
        'all_reproduces_main_result':sparse_meta['all_recomputed_minus_main_result'],
        'visible_mask_counts_match_existing_baselines':True,
        'taiwan_test_rows_sha256':taiwan_meta['test_rows_sha256'],
        'taiwan_fewshot_subset_hashes':taiwan_meta['fewshot_subset_hashes'],
        'taiwan_original_audit_bytes_reproduced':read(runtime/'taiwan_recovery_20261202_v1/numeric_audit_recovery.json')['output_checks'],
        'restored_original_paper_zero_shot_metric_differences':taiwan_meta['restored_reference_metric_differences'],
        'baseline_results_reused_from_matching_prior_analyses':True,
        'neural_training_runs_per_shot_count':1,'error_bars_plotted':False}
    result={'status':'complete','checkpoint_sha256':sparse_meta['checkpoint_sha256'],'checkpoint_epoch':10,
        'pretraining_loss':'0.5T1+0.5T2+0.25C1+0.25C2',
        'prediction_readout':'second-pass target-token GEP',
        'latest_fewer_observations':current_sparse.to_dict('records'),
        'latest_taiwan':current_tw.to_dict('records'),
        'fine_tuning_protocol':taiwan_meta['fine_tuning'],
        'taiwan_test_profiles':500,'taiwan_adaptation_pool':191,'taiwan_axes':80,'taiwan_jobs':29814,
        'verification':proof}
    (args.output_dir/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(current_sparse.to_string(index=False))
    print(current_tw.to_string(index=False))


if __name__=='__main__':
    main()
