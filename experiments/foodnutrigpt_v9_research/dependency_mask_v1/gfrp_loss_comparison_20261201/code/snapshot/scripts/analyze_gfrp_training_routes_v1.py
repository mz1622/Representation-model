"""Evaluate the fixed three-route comparison and its original representation cohort."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('NUMBA_NUM_THREADS','1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
import umap

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from foodcomp.dependency_mask_analysis_v1 import extract_food_embeddings, load_dependency_model
from foodcomp.dependency_mask_v1 import DependencyMaskPolicy
from foodcomp.research_dependency_mask_v1 import attach_complete_test, masked_axis_batch, score_profile_axis_macro
from foodcomp.research_no_foodname_v1 import numeric_only_training_view, inverse_values
from foodcomp.research_r0 import ResearchData, digest, write_json
from analyze_gfrp_umap_grid_v1 import CATEGORIES, array_hash
from analyze_macro_n28_all_profile_silhouette_v1 import exact_all_profile_silhouettes
from analyze_macro_n28_representation_silhouette_v1 import build_pca

ROUTE_NAMES = {'route1':'GFRP2 only', 'route2':'GFRP1 then GFRP2', 'route3':'Two pass + GFRP2 (1:1)'}


@torch.inference_mode()
def predictions(model, data, policy, jobs, device, kind, batch_size=256):
    parts = []
    model.eval()
    for start in range(0,len(jobs),batch_size):
        part = jobs.iloc[start:start+batch_size]
        rows = part.profile_index.to_numpy(dtype=np.int64)
        axes = part.axis_index.to_numpy(dtype=np.int64)
        packed = masked_axis_batch(data, rows, axes, policy, device)
        if kind == 'gfrp1':
            _, food, _ = model.forward_details(*packed)
            z = model.mvc_from_food(food, packed[3], packed[4])
        else:
            z = model(*packed)
        raw = inverse_values(z[:,0].cpu().numpy(), data.scale[axes])
        parts.append(pd.DataFrame({'profile_index':rows,'axis_index':axes,'prediction':raw}))
    return pd.concat(parts,ignore_index=True)


def score_embedding(values, labels):
    codes = pd.Categorical(labels,categories=[name for name,_ in CATEGORIES]).codes
    if (codes < 0).any():
        raise ValueError('Unknown cohort category')
    _, scores = exact_all_profile_silhouettes(values,codes,block_size=512)
    return float(scores.mean()), scores


def load_inputs(args):
    reference = json.loads((args.reference_dir / 'manifest.json').read_text(encoding='utf-8'))
    if umap.__version__ != reference['umap_version']:
        raise ValueError('UMAP package differs from the original fixed comparison')
    data = numeric_only_training_view(ResearchData(args.data_dir))
    test_rows, jobs, audit = attach_complete_test(data,args.frozen_data_dir,args.split_path)
    if len(test_rows) != 7452 or len(jobs) != 209930 or jobs.axis_index.nunique() != 187:
        raise ValueError('The full external validation panel differs')
    cohort = pd.read_csv(args.reference_dir / 'cohort.csv')
    rows = cohort.profile_index.to_numpy(dtype=np.int64)
    if len(rows) != 1634 or array_hash(rows) != reference['profile_rows_sha256']:
        raise ValueError('Original representation cohort mismatch')
    if not np.isin(rows,test_rows).all() or (data.observed[rows].sum(1) < 28).any():
        raise ValueError('Invalid representation coverage or partition')
    labels = cohort.category.to_numpy(dtype=str)
    if pd.Series(labels).value_counts().to_dict() != reference['category_counts']:
        raise ValueError('Original category counts differ')
    for key,path in [('data_sha256',args.data_dir/'manifest.json'),('split_sha256',args.split_path),('mask_sha256',args.policy_manifest)]:
        if digest(path) != reference[key]:
            raise ValueError('Reference input hash mismatch: '+key)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    return data,jobs,cohort,rows,labels,reference,device


def prepare(args):
    data,jobs,cohort,rows,labels,reference,device = load_inputs(args)
    args.cache_dir.mkdir(parents=True,exist_ok=False)
    cohort.to_csv(args.cache_dir/'cohort.csv',index=False)
    controls = [
        ('FoodFormer (paper checkpoint)',args.verified_dir/'v5_best_validation.pt',2,'token2','foodformer_best', 'FoodFormer · second forward'),
        ('V5 continuation parent',args.verified_dir/'v5_final.pt',2,'token2','v5_parent',None),
        ('Original GFRP1',args.verified_dir/'gfrp/mvc_best_validation.pt',1,'gfrp1','gfrp1','V5+GFRP · first forward'),
    ]
    summary = []
    per_category = []
    manifest = {'status':'running','data_sha256':digest(args.data_dir/'manifest.json'),
                'split_sha256':digest(args.split_path),'cohort_sha256':reference['profile_rows_sha256'],
                'umap':reference['umap'],'models':{},'training_performed':False}
    write_json(args.cache_dir/'manifest.json',manifest)
    with threadpool_limits(limits=4):
        for name,path,forward,kind,key,reference_name in controls:
            model,checkpoint,_ = load_dependency_model(path,data,args.policy_manifest,device)
            values = extract_food_embeddings(model,data,rows,device,forward_pass=forward)
            embedding_path = args.cache_dir/(key+'_192d.npy')
            np.save(embedding_path,values)
            silhouette,scores = score_embedding(values,labels)
            predicted = predictions(model,data,DependencyMaskPolicy(data.axes),jobs,device,kind)
            metrics,axes,_ = score_profile_axis_macro(data,jobs,predicted)
            axes.to_csv(args.cache_dir/(key+'_axis_metrics.csv'),index=False)
            summary.append({'method':name,'key':key,'mae':metrics['macro_scaled_log_mae'],
                            'rmse':metrics['macro_scaled_log_rmse'],'silhouette':silhouette,
                            'epoch':checkpoint['completed_epoch'],'checkpoint_sha256':digest(path)})
            per_category.extend({'method':name,'category':category,'silhouette':float(value)} for (category,_),value in zip(CATEGORIES,scores))
            expected = reference['embedding_files'].get(reference_name,{})
            manifest['models'][key] = {'checkpoint':str(path),'checkpoint_sha256':digest(path),
                                      'embedding_sha256':digest(embedding_path),
                                      'matches_prior_embedding_hash':digest(embedding_path)==expected.get('sha256') if expected else None,
                                      'representation_pass':forward}
            del model
            if device.type=='cuda':torch.cuda.empty_cache()
            print(name+': reference predictions and embeddings prepared',flush=True)
        pca_values,pca = build_pca(data)
        candidates = [('PCA','pca',pca_values[rows],'PCA-192'),
                      ('Random','random',np.random.default_rng(reference['random_seed']).normal(size=(len(rows),192)).astype(np.float32),'Random-192')]
        for name,key,values,reference_name in candidates:
            path=args.cache_dir/(key+'_192d.npy');np.save(path,values)
            silhouette,scores=score_embedding(values,labels)
            summary.append({'method':name,'key':key,'mae':None,'rmse':None,'silhouette':silhouette,'epoch':None})
            per_category.extend({'method':name,'category':category,'silhouette':float(value)} for (category,_),value in zip(CATEGORIES,scores))
            manifest['models'][key]={'embedding_sha256':digest(path),
                                    'matches_prior_embedding_hash':digest(path)==reference['embedding_files'][reference_name]['sha256']}
        manifest['pca_explained_variance_fraction']=float(pca.explained_variance_ratio_.sum())
    expected_scores=pd.read_csv(args.reference_dir/'silhouette_summary.csv').set_index('method')
    score_names={'foodformer_best':'FoodFormer · second forward','gfrp1':'V5+GFRP · first forward','pca':'PCA-192','random':'Random-192'}
    for item in summary:
        if item['key'] in score_names:
            old=float(expected_scores.loc[score_names[item['key']],'mean_one_vs_rest_cosine_silhouette'])
            if abs(item['silhouette']-old)>2e-6:raise ValueError('Frozen representation score did not reproduce: '+item['method'])
    pd.DataFrame(summary).to_csv(args.cache_dir/'controls.csv',index=False)
    pd.DataFrame(per_category).to_csv(args.cache_dir/'silhouette_categories.csv',index=False)
    manifest['status']='complete';write_json(args.cache_dir/'manifest.json',manifest)


def draw_plots(points,scores,destination):
    order=['V5 continuation parent',*ROUTE_NAMES.values()]
    fig,axes=plt.subplots(1,4,figsize=(15,4.3))
    for axis,name in zip(axes,order):
        for category,color in CATEGORIES:
            part=points[points.method.eq(name)&points.category.eq(category)]
            axis.scatter(part.umap_1,part.umap_2,s=3,alpha=.75,c=color,linewidths=0,rasterized=True)
        axis.set_title(name,fontsize=10);axis.set_xticks([]);axis.set_yticks([])
        axis.set_aspect('equal',adjustable='datalim')
        axis.set_xlabel('UMAP 1');axis.set_ylabel('UMAP 2')
        for spine in axis.spines.values():spine.set_visible(False)
    handles=[Line2D([],[],marker='o',linestyle='',color=color,markersize=5,label=category) for category,color in CATEGORIES]
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(bottom=.21,wspace=.22,left=.035,right=.99,top=.9)
    for extension in ('png','pdf'):fig.savefig(destination/f'umap_comparison.{extension}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    fig,axis=plt.subplots(figsize=(8.5,5))
    selected=scores.copy()
    colors=['#17365D' if key not in ('pca','random') else '#999999' for key in selected.key]
    bars=axis.barh(selected.method,selected.silhouette,color=colors)
    axis.invert_yaxis();axis.axvline(0,color='grey',lw=.7)
    maximum=float(selected.silhouette.max());minimum=min(0.,float(selected.silhouette.min()))
    span=max(maximum-minimum,.03)
    for bar,value in zip(bars,selected.silhouette):
        axis.text(value+span*.02,bar.get_y()+bar.get_height()/2,f'{value:.4f}',va='center',fontsize=9)
    axis.set_xlim(minimum-span*.04,maximum+span*.2)
    axis.set_xlabel('Mean one versus rest cosine silhouette (192 dimensions)')
    axis.set_title('Silhouette on food categories')
    axis.spines[['top','right']].set_visible(False);fig.tight_layout()
    for extension in ('png','pdf'):fig.savefig(destination/f'silhouette_comparison.{extension}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def final(args):
    while True:
        for attempt in range(3):
            try:
                plan=json.loads((args.training_dir/'manifest.json').read_text(encoding='utf-8'))
                break
            except json.JSONDecodeError:
                if attempt==2:raise
                time.sleep(.1)
        if plan['status']=='complete':break
        if plan['status']=='failed':raise RuntimeError('Training failed: '+plan.get('error','unknown'))
        if not args.wait:raise ValueError('All four training stages must finish before final evaluation')
        time.sleep(15)
    cache=json.loads((args.cache_dir/'manifest.json').read_text(encoding='utf-8'))
    if cache['status']!='complete':raise ValueError('Reference cache is incomplete')
    data,jobs,cohort,rows,labels,reference,device=load_inputs(args)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    args.report_dir.mkdir(parents=True,exist_ok=True)
    policy=DependencyMaskPolicy(data.axes)
    controls=pd.read_csv(args.cache_dir/'controls.csv')
    summaries=[];points=[];categories=[]
    with threadpool_limits(limits=4):
        parent_values=np.load(args.cache_dir/'v5_parent_192d.npy')
        normalized=parent_values/np.maximum(np.linalg.norm(parent_values,axis=1,keepdims=True),1e-12)
        xy=umap.UMAP(**reference['umap']).fit_transform(normalized).astype(np.float32)
        points.append(cohort.assign(method='V5 continuation parent',umap_1=xy[:,0],umap_2=xy[:,1]))
        for route,name in ROUTE_NAMES.items():
            stage=[s for s in plan['stages'] if s['route']==route][-1]
            stage_dir=args.training_dir/route/f'phase{stage["phase"]}_{stage["objective"]}'
            checkpoint_path=stage_dir/'best_validation.pt'
            if digest(checkpoint_path)!=stage['best_checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
            model,checkpoint,_=load_dependency_model(checkpoint_path,data,args.policy_manifest,device)
            predicted=predictions(model,data,policy,jobs,device,'gfrp2')
            metrics,per_axis,_=score_profile_axis_macro(data,jobs,predicted)
            predicted.to_parquet(args.output_dir/(route+'_predictions.parquet'),index=False)
            per_axis.to_csv(args.output_dir/(route+'_axis_metrics.csv'),index=False)
            values=extract_food_embeddings(model,data,rows,device,forward_pass=2)
            np.save(args.output_dir/(route+'_food2_192d.npy'),values)
            silhouette,per_class=score_embedding(values,labels)
            normalized=values/np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)
            xy=umap.UMAP(**reference['umap']).fit_transform(normalized).astype(np.float32)
            points.append(cohort.assign(method=name,umap_1=xy[:,0],umap_2=xy[:,1]))
            stages=[s for s in plan['stages'] if s['route']==route]
            summaries.append({'method':name,'key':route,'mae':metrics['macro_scaled_log_mae'],
                              'rmse':metrics['macro_scaled_log_rmse'],'silhouette':silhouette,
                              'training_epochs':20*len(stages),'best_epoch_in_final_stage':stage['best_epoch'],
                              'internal_validation_mae':stage['best_validation_metrics']['macro_scaled_log_mae'],
                              'training_seconds':sum(s['elapsed_seconds'] for s in stages),
                              'parameters':sum(p.numel() for p in model.parameters()),
                              'checkpoint_sha256':digest(checkpoint_path)})
            categories.extend({'method':name,'category':category,'silhouette':float(value)} for (category,_),value in zip(CATEGORIES,per_class))
            del model
            if device.type=='cuda':torch.cuda.empty_cache()
    results=pd.concat([controls,pd.DataFrame(summaries)],ignore_index=True)
    all_points=pd.concat(points,ignore_index=True)
    results.to_csv(args.output_dir/'comparison_metrics.csv',index=False)
    all_points.to_csv(args.output_dir/'umap_coordinates.csv.gz',index=False)
    pd.DataFrame(categories).to_csv(args.output_dir/'new_route_category_silhouettes.csv',index=False)
    draw_plots(all_points,results,args.report_dir)
    results.to_csv(args.report_dir/'comparison_metrics.csv',index=False)
    selected=min(summaries,key=lambda row:row['internal_validation_mae'])
    manifest={'status':'complete','data_sha256':digest(args.data_dir/'manifest.json'),
              'split_sha256':digest(args.split_path),'external_profiles':7452,'external_jobs':209930,'targets':187,
              'cohort_profiles':len(rows),'cohort_sha256':reference['profile_rows_sha256'],'umap':reference['umap'],
              'new_route_representation_pass':2,'category_labels_used_for_training':False,'training_performed':False,
              'new_route_prediction_readout':'second_pass_food_gfrp_head',
              'umap_version':umap.__version__,'analysis_code_sha256':digest(Path(__file__)),
              'training_manifest_sha256':digest(args.training_dir/'manifest.json'),
              'reference_cache_manifest_sha256':digest(args.cache_dir/'manifest.json'),
              'selected_by_internal_validation':selected['method'],'results':results.astype(object).where(pd.notna(results),None).to_dict('records')}
    write_json(args.output_dir/'manifest.json',manifest)
    write_json(args.report_dir/'results.json',manifest)
    print(results[['method','mae','rmse','silhouette']].to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','final'))
    for name in ('data-dir','frozen-data-dir','split-path','policy-manifest','verified-dir','reference-dir','cache-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('training-dir','output-dir','report-dir'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--cuda-memory-fraction',type=float,default=.15)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args)
    else:final(args)


if __name__=='__main__':main()
