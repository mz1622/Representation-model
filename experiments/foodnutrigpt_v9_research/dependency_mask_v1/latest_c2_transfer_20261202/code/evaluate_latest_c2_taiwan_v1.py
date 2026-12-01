"""Frozen Taiwan zero-shot and protocol-matched 8/32/128-shot continuation."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('runtime-root','project-root','output-dir','report-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    root=args.runtime_root
    source=root/'training_source_v1'
    sys.path[:0]=[str(source),str(source/'src'),str(source/'scripts')]
    from foodcomp.research_r0 import ResearchData,digest,write_json
    from foodcomp.research_no_foodname_v1 import numeric_only_training_view
    from foodcomp.research_dependency_mask_v1 import predict_transformer,score_profile_axis_macro
    from foodcomp.dependency_mask_v1 import DependencyMaskPolicy
    from foodcomp.dependency_mask_analysis_v1 import load_dependency_model
    from foodcomp.taiwan_deduplicated_v1 import attach_clean_panel,group_aware_split,coverage_nested_order,row_hash
    from run_taiwan_deduplicated_v5_finetune_v1 import fine_tune_once
    data_dir=root/'rebuilt/development/v5'
    policy_path=root/'verified/dependency_mask/manifest.json'
    recovery=root/'taiwan_recovery_20261202_v1'
    audit=recovery/'audit_v5'
    ledger=recovery/'overlap_v5/food_overlap_ledger.csv'
    fixed=json.loads((recovery/'fixed_panel_verified.json').read_text(encoding='utf-8'))
    checkpoint_path=root/'training_original_gfrp_quarter_c2_20261201_v1/mvc_best_validation.pt'
    checkpoint_sha='3cd4c21056cc2d9533057c18807f87a817de8dd6b20bd1e95fe87b1bb903602d'
    if digest(checkpoint_path)!=checkpoint_sha or digest(ledger)!=fixed['overlap_ledger_sha256']:
        raise ValueError('Checkpoint or Taiwan exclusion ledger changed')
    torch.set_num_threads(4)
    device=torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.4)
    data=numeric_only_training_view(ResearchData(data_dir,'quarantined'))
    jobs,clean_jobs,clean,panel,axes=attach_clean_panel(data,audit,ledger)
    test,pool=group_aware_split(clean,fixed['fixed_test_food_ids'])
    test_jobs=clean_jobs[clean_jobs.profile_index.isin(test)].reset_index(drop=True)
    if len(test_jobs)!=29814 or row_hash(test)!=fixed['test_rows_sha256']:
        raise ValueError('Frozen Taiwan evaluation profiles differ')
    supervised=np.zeros(data.observed.shape,dtype=bool)
    supervised[jobs.profile_index,jobs.axis_index]=True
    order,_=coverage_nested_order(pool,axes,supervised,20261027)
    subsets={n:np.sort(order[:n]) for n in (8,32,128)}
    if any(row_hash(v)!=fixed['few_shot_subsets'][str(n)] for n,v in subsets.items()):
        raise ValueError('Few-shot subset differs from the original')
    policy=DependencyMaskPolicy(data.axes)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    args.report_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    model,initial,config=load_dependency_model(checkpoint_path,data,policy_path,device)
    manifest={'status':'running','checkpoint_sha256':checkpoint_sha,'checkpoint_epoch':10,
        'prediction_readout':'second-pass target-token GEP','data_sha256':digest(data_dir/'manifest.json'),
        'mask_sha256':digest(policy_path),'overlap_ledger_sha256':digest(ledger),
        'clean_profiles':691,'test_profiles':500,'fewshot_pool_profiles':191,'axes':80,'jobs':29814,
        'test_rows_sha256':row_hash(test),'fewshot_subset_hashes':fixed['few_shot_subsets'],
        'shots':[0,8,32,128],'fine_tuning':{'epochs':20,'optimizer':'AdamW','learning_rate':1e-4,
            'weight_decay':1e-4,'gradient_clip_norm':1,'batch_size':config.batch_size,
            'objective':'0.5 first-pass GEP MAE + 0.5 second-pass GEP MAE, axis-balanced',
            'auxiliary_gepc_loss_used':False,'normalization':'frozen original training scales',
            'checkpoint_selection':'fixed final fine-tuning epoch 20','independent_restart_for_each_shot_count':True,
            'test_used_for_training_or_selection':False},'training_runs_per_shot_count':1,
        'code_sha256':digest(Path(__file__))}
    write_json(args.output_dir/'manifest.json',manifest)
    test_jobs[['profile_index','axis_index']].to_csv(args.output_dir/'test_job_keys.csv',index=False)
    for shots,selected in subsets.items():
        np.save(args.output_dir/f'fewshot_rows_{shots}.npy',selected)
    started=time.monotonic()
    records=[]
    try:
        # Restoration check using the frozen paper checkpoint before evaluating the new model.
        old_path=root/'verified/v5_best_validation.pt'
        old,_,_=load_dependency_model(old_path,data,policy_path,device)
        restored=predict_transformer(old,data,policy,test_jobs,device,256,True)
        previous,_,_=score_profile_axis_macro(data,test_jobs,restored)
        reference_mae=.188987100769959
        reference_rmse=.364079984366757
        errors={'mae':previous['macro_scaled_log_mae']-reference_mae,
                'rmse':previous['macro_scaled_log_rmse']-reference_rmse}
        if max(abs(x) for x in errors.values())>2e-7:
            raise ValueError('Restored Taiwan data do not reproduce the existing paper result')
        manifest['restored_reference_metric_differences']=errors
        del old,restored
        prediction=predict_transformer(model,data,policy,test_jobs,device,256,True)
        metrics,per_axis,_=score_profile_axis_macro(data,test_jobs,prediction)
        prediction.to_parquet(args.output_dir/'zero_shot_predictions.parquet',index=False)
        per_axis.drop(columns='raw_mae').to_csv(args.report_dir/'axis_metrics_0.csv',index=False)
        records.append({'shots':0,'mae':metrics['macro_scaled_log_mae'],'rmse':metrics['macro_scaled_log_rmse'],
                        'training_profiles':0,'training_jobs':0})
        pd.DataFrame(records).to_csv(args.report_dir/'results.csv',index=False)
        del model,prediction
        print('zero-shot evaluation and restoration check complete',flush=True)
        checkpoint_files={}
        for shots,selected in subsets.items():
            model,metrics,per_axis,history,metadata=fine_tune_once(data,jobs,policy,checkpoint_path,policy_path,
                selected,test_jobs,20261027,device,20,1e-4,config.batch_size)
            records.append({'shots':shots,'mae':metrics['macro_scaled_log_mae'],'rmse':metrics['macro_scaled_log_rmse'],
                'training_profiles':len(selected),'training_jobs':metadata['train_jobs']})
            per_axis.drop(columns='raw_mae').to_csv(args.report_dir/f'axis_metrics_{shots}.csv',index=False)
            history.to_csv(args.output_dir/f'training_history_{shots}.csv',index=False)
            final=copy.copy(initial)
            final.update(completed_epoch=20,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                parent_checkpoint_sha256=checkpoint_sha,fine_tuning_shots=shots,completed_fine_tuning_epochs=20,
                fine_tuning_objective='0.5 GEP1 + 0.5 GEP2',loss_weights={'gep1':.5,'gep2':.5},
                auxiliary_gepc_loss_used=False,test_used_for_training_or_selection=False)
            output=args.output_dir/f'fewshot_{shots}_final.pt'
            torch.save(final,output)
            checkpoint_files[str(shots)]={'sha256':digest(output),'filename':output.name}
            pd.DataFrame(records).to_csv(args.report_dir/'results.csv',index=False)
            del model,final
            torch.cuda.empty_cache()
            print(f'{shots}-shot fine-tuning, 20 epochs, complete',flush=True)
        manifest.update(status='complete',results=records,fine_tuned_checkpoints=checkpoint_files,
            elapsed_seconds=time.monotonic()-started)
        write_json(args.output_dir/'manifest.json',manifest)
        write_json(args.report_dir/'manifest.json',manifest)
        print(pd.DataFrame(records).to_string(index=False),flush=True)
    except Exception as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}')
        write_json(args.output_dir/'manifest.json',manifest)
        raise


if __name__=='__main__':
    main()
