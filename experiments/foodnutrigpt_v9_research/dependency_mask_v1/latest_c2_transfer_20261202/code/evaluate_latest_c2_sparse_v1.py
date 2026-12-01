"""Evaluate the latest C2 model on every frozen external profile-axis task."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime-root','project-root','output-dir','report-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    root=args.runtime_root
    source=root/'training_source_v1'
    sys.path[:0]=[str(source/'src'),str(source/'scripts')]
    from foodcomp.research_r0 import ResearchData,digest,write_json
    from foodcomp.research_no_foodname_v1 import numeric_only_training_view,inverse_values
    from foodcomp.research_dependency_mask_v1 import attach_complete_test,score_profile_axis_macro
    from foodcomp.dependency_mask_v1 import DependencyMaskPolicy
    from foodcomp.dependency_mask_analysis_v1 import dependency_visible,load_dependency_model,predict_normalized
    from run_balanced_dependency_sparse_v1 import visible_for_repeat
    checkpoint_path=root/'training_original_gfrp_quarter_c2_20261201_v1/mvc_best_validation.pt'
    expected_sha='3cd4c21056cc2d9533057c18807f87a817de8dd6b20bd1e95fe87b1bb903602d'
    if digest(checkpoint_path)!=expected_sha:
        raise ValueError('Wrong latest checkpoint')
    data_dir=root/'rebuilt/development/v5'
    frozen=root/'rebuilt/data/processed/global_foodnutrigpt_balanced_source_category_split_v5'
    split=root/'rebuilt/data/splits/global_foodnutrigpt_balanced_source_category_split_v5/splits.json'
    policy_path=root/'verified/dependency_mask/manifest.json'
    reference=json.loads((args.project_root/'paper/results/foodformer_prediction_only_20261120_v1.json').read_text(encoding='utf-8'))
    for key,path in [('data_manifest_sha256',data_dir/'manifest.json'),('split_sha256',split),('policy_manifest_sha256',policy_path)]:
        if digest(path)!=reference[key]:
            raise ValueError('Paper protocol differs: '+key)
    torch.set_num_threads(4)
    device=torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.4)
    data=numeric_only_training_view(ResearchData(data_dir,'quarantined'))
    _,jobs,panel=attach_complete_test(data,frozen,split)
    jobs=jobs.sort_values(['profile_index','axis_index']).reset_index(drop=True)
    if len(jobs)!=209930 or jobs.profile_index.nunique()!=7452 or jobs.axis_index.nunique()!=187:
        raise ValueError('External panel differs')
    rows=jobs.profile_index.to_numpy(np.int64)
    axes=jobs.axis_index.to_numpy(np.int64)
    policy=DependencyMaskPolicy(data.axes)
    full=dependency_visible(data,policy,rows,axes)
    n_visible=full.sum(1)
    model,checkpoint,_=load_dependency_model(checkpoint_path,data,policy_path,device)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    args.report_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    jobs[['profile_index','axis_index']].to_csv(args.output_dir/'job_keys.csv',index=False)
    manifest={'status':'running','checkpoint_sha256':expected_sha,'checkpoint_epoch':checkpoint['completed_epoch'],
        'prediction_readout':'second-pass target-token GEP','profiles':7452,'jobs':209930,'axes':187,
        'data_sha256':digest(data_dir/'manifest.json'),'split_sha256':digest(split),'mask_sha256':digest(policy_path),
        'budgets':[5,10,20,40,'all'],'finite_mask_repeats':3,
        'mask_rule':'same visible_for_repeat function and profile-axis order as the full external paper analysis',
        'profile_selection':'all profiles with an observed target, including zero visible context',
        'code_sha256':digest(Path(__file__))}
    write_json(args.output_dir/'manifest.json',manifest)
    started=time.monotonic()
    records=[]

    def record(budget,repeat,predicted,visible):
        frame=jobs[['profile_index','axis_index']].copy()
        frame['prediction']=inverse_values(predicted,data.scale[axes])
        metrics,per_axis,_=score_profile_axis_macro(data,jobs,frame)
        if len(per_axis)!=187:
            raise ValueError('Lost an evaluation axis')
        per_axis.drop(columns='raw_mae').to_csv(args.output_dir/f'axis_metrics_{budget}_{repeat}.csv',index=False)
        records.append({'visible_budget':str(budget),'repeat':repeat,'mean_visible':float(visible.sum(1).mean()),
            'mae':metrics['macro_scaled_log_mae'],'rmse':metrics['macro_scaled_log_rmse']})
        pd.DataFrame(records).to_csv(args.report_dir/'runs.csv',index=False)
        return metrics

    try:
        all_values=predict_normalized(model,data,rows,axes,full,device,256,two_pass=True)
        all_metrics=record('all',-1,all_values,full)
        expected=json.loads((args.project_root/'reports/original_gfrp_quarter_c2_20261201_v1/results.json').read_text(encoding='utf-8'))['current']
        all_differences={m:all_metrics['macro_scaled_log_'+m]-expected[m] for m in ['mae','rmse']}
        if max(abs(x) for x in all_differences.values())>2e-7:
            raise ValueError('All does not reproduce the latest main result')
        print('all-observation panel verified',flush=True)
        for budget in [5,10,20,40]:
            changed=n_visible>budget
            for repeat in range(3):
                visible=visible_for_repeat(full,budget,repeat)
                values=all_values.copy()
                values[changed]=predict_normalized(model,data,rows[changed],axes[changed],visible[changed],device,512,two_pass=True)
                record(budget,repeat,values,visible)
                print(f'budget {budget}, draw {repeat+1}/3 complete',flush=True)
        results=pd.DataFrame(records)
        summary=results.groupby('visible_budget',as_index=False).agg(mae=('mae','mean'),rmse=('rmse','mean'),
            mean_visible=('mean_visible','mean'),mask_draws=('repeat','size'))
        summary['order']=summary.visible_budget.map({'5':0,'10':1,'20':2,'40':3,'all':4})
        summary.sort_values('order').drop(columns='order').to_csv(args.report_dir/'summary.csv',index=False)
        manifest.update(status='complete',all_recomputed_minus_main_result=all_differences,
            job_keys_sha256=digest(args.output_dir/'job_keys.csv'),elapsed_seconds=time.monotonic()-started)
        write_json(args.output_dir/'manifest.json',manifest)
        write_json(args.report_dir/'manifest.json',manifest)
        print(summary.to_string(index=False),flush=True)
    except Exception as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}')
        write_json(args.output_dir/'manifest.json',manifest)
        raise


if __name__=='__main__':
    main()
