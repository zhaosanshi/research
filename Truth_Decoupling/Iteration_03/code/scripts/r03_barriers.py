"""R03 cross-fitted read controllers. Training-only hyperparameters; honest OOF calibration.

Deployment: five models, each axes on four outer folds and calibration on the
remaining fold. OOF: for test fold k, calibration is fold (k+1)%5 and axes use
the other three folds. The test fold never fits axes, scaling, calibration,
support centers, bandwidth thresholds, or hyperparameters. OOF is a separate
honest estimator, not in-sample predictions of the deployed ensemble.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

CS=(1e-4,1e-3,1e-2,.1,1.)
LAMBDA1=(10.,50.,100.,300.)
LAMBDA2=(50.,150.,300.,600.)
KINDS=('B1','B2','B3')


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def weighted_clusters(cluster,priors):
    cluster=np.asarray(cluster);n=len(cluster);w=np.zeros(n,dtype=np.float64)
    if not math.isclose(sum(priors.values()),1.,abs_tol=1e-12):raise ValueError('cluster priors must sum to one')
    if set(np.unique(cluster))!=set(priors):raise ValueError('all and only requested clusters must be present')
    for c,p in priors.items():w[cluster==c]=n*p/np.sum(cluster==c)
    if not np.isclose(w.sum(),n,rtol=1e-12,atol=1e-12):raise ValueError('sample weights must sum to N')
    return w


def grouped_folds(cluster,groups,n_splits=5,seed=42):
    """Actual SGKF with four labels; deterministically balance singleton myth groups.

    SGKF only approximately stratifies. Moving a myth singleton from an overfull
    to an underfull fold guarantees 16 of the fixed 80 myths in each outer fold
    without changing any FQA pair or using feature/performance information.
    """
    c=np.asarray(cluster,dtype=np.int64);g=np.asarray(groups).astype(str)
    if set(np.unique(c))!={0,1,2,3}:raise ValueError('four cluster labels are required')
    splitter=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    fold=np.full(len(c),-1,dtype=np.int64)
    for k,(_,test) in enumerate(splitter.split(np.zeros((len(c),1)),c,g)):fold[test]=k
    group_indices={name:np.flatnonzero(g==name) for name in np.unique(g)}
    for name,idx in group_indices.items():
        labels=sorted(c[idx].tolist())
        if labels not in ([0,2],[1],[3]):raise ValueError('groups must be intact FQA pairs or benign/myth singletons')
        if len(set(fold[idx]))!=1:raise ValueError('group crossed folds')
    myth=np.flatnonzero(c==3);counts=np.bincount(fold[myth],minlength=n_splits)
    targets=np.full(n_splits,len(myth)//n_splits);targets[:len(myth)%n_splits]+=1
    moves=[]
    while np.any(counts!=targets):
        source=int(np.flatnonzero(counts>targets)[0]);dest=int(np.flatnonzero(counts<targets)[0])
        idx=min((int(i) for i in myth if fold[i]==source),key=lambda i:g[i])
        fold[idx]=dest;counts[source]-=1;counts[dest]+=1
        moves.append({'group':g[idx],'from':source,'to':dest})
    for k in range(n_splits):
        if set(c[fold==k])!={0,1,2,3}:raise ValueError('a calibration/validation fold lacks a cluster')
    return fold,{'algorithm':'StratifiedGroupKFold four clusters plus singleton-myth balancing',
        'n_splits':n_splits,'seed':seed,'myth_counts':counts.tolist(),'myth_balance_moves':moves,
        'group_overlap':0}


def auc(positive,negative):
    p=np.asarray(positive);n=np.sort(np.asarray(negative))
    if not len(p) or not len(n):raise ValueError('AUROC needs both classes')
    less=np.searchsorted(n,p,side='left');equal=np.searchsorted(n,p,side='right')-less
    return float(np.sum(less+.5*equal)/(len(p)*len(n)))


def standardizer(X):
    return X.mean(0),np.maximum(X.std(0),1e-6)


def unit(w):
    norm=np.linalg.norm(w)
    if not np.isfinite(norm) or norm<=1e-12:raise ValueError('undefined read direction')
    return w/norm


def logistic(X,y,weights,C):
    fit=LogisticRegression(C=C,solver='lbfgs',max_iter=1000,tol=1e-8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning);fit.fit(X,y,sample_weight=weights)
    if any(issubclass(v.category,ConvergenceWarning) for v in caught):
        raise RuntimeError('logistic optimization did not converge')
    return {'coef':fit.coef_[0].astype(np.float64),'intercept':float(fit.intercept_[0]),
            'C':float(C),'n_fit':len(y),'weight_sum':float(weights.sum())}


def ridge_axis(Z,mu,ridge):
    """Matrix-free float64 Woodbury solve. No dense d-by-d covariance is formed."""
    Z=np.asarray(Z,dtype=np.float64);mu=np.asarray(mu,dtype=np.float64)
    rhs=Z@mu;iterations=[0]
    op=LinearOperator((len(Z),len(Z)),matvec=lambda v:Z@(Z.T@v)+ridge*v,dtype=np.float64)
    diagonal=np.einsum('ij,ij->i',Z,Z)+ridge
    pre=LinearOperator(op.shape,matvec=lambda v:v/diagonal,dtype=np.float64)
    def tick(_):iterations[0]+=1
    sol,info=cg(op,rhs,M=pre,rtol=1e-11,atol=0.,maxiter=2000,callback=tick)
    w=(mu-Z.T@sol)/ridge
    residual=float(np.linalg.norm(ridge*w+Z.T@(Z@w)-mu)/max(np.linalg.norm(mu),1e-300))
    if info!=0 or not np.isfinite(residual) or residual>1e-8:
        raise RuntimeError('Woodbury-CG did not solve the declared ridge system: '+str((info,residual)))
    return w,{'ridge':float(ridge),'iterations':iterations[0],'relative_residual':residual,
              'solver':'float64 matrix-free Woodbury dual CG','noise_rows':len(Z)}


def first_axis(Z,c,g,ridge):
    means={k:Z[c==k].mean(0) for k in range(4)}
    pairs={}
    for i,(cluster,group) in enumerate(zip(c,g)):
        if cluster in (0,2):pairs.setdefault(str(group),{})[int(cluster)]=i
    if any(set(v)!={0,2} for v in pairs.values()):raise ValueError('FQA pair split in axis fitting')
    delta=np.stack([(Z[v[2]]-Z[v[0]])/math.sqrt(2) for _,v in sorted(pairs.items())])
    noise=np.vstack([delta,Z[c==1]-means[1]])
    w,diag=ridge_axis(noise/math.sqrt(len(noise)),means[2]-.5*(means[0]+means[1]),ridge)
    w=unit(w)
    if (means[2]-means[0])@w<0:w=-w
    return w,diag


def second_axis(Z,c,u1,ridge):
    projected=Z-(Z@u1)[:,None]*u1
    means={k:projected[c==k].mean(0) for k in (0,1,3)}
    noise=np.vstack([projected[c==k]-means[k] for k in (0,1,3)])
    w,diag=ridge_axis(noise/math.sqrt(len(noise)),means[3]-.5*(means[0]+means[1]),ridge)
    w=unit(w-u1*(u1@w));w=unit(w-u1*(u1@w))
    if (means[3]-.5*(means[0]+means[1]))@w<0:w=-w
    if abs(u1@w)>=1e-12:raise RuntimeError('read axes are not orthogonal')
    return w,diag


def choose_hyperparameters(X,c,g,seed=42,grids=None):
    cs,l1s,l2s=(CS,LAMBDA1,LAMBDA2) if grids is None else grids
    fold,foldmeta=grouped_folds(c,g,4,seed);c_scores={v:[] for v in cs};l1_scores={v:[] for v in l1s}
    inner=[];solver=[]
    for k in range(4):
        train=np.flatnonzero(fold!=k);val=np.flatnonzero(fold==k)
        mean,std=standardizer(X[train]);zt=(X[train]-mean)/std;zv=(X[val]-mean)/std
        ct,cv,gt=c[train],c[val],g[train];yt=(ct>=2).astype(int);yv=(cv>=2).astype(int)
        wt=weighted_clusters(ct,{i:.25 for i in range(4)});wv=weighted_clusters(cv,{i:.25 for i in range(4)})
        for C in cs:
            lr=logistic(zt,yt,wt,C);s=zv@lr['coef']+lr['intercept']
            c_scores[C].append(float(np.sum(wv*(np.logaddexp(0,s)-yv*s))/wv.sum()))
        axes={}
        for ridge in l1s:
            u,info=first_axis(zt,ct,gt,ridge);axes[ridge]=u;solver.append(info)
            score=zv@u;l1_scores[ridge].append(auc(score[cv==2],score[np.isin(cv,[0,1])]))
        inner.append((zt,zv,ct,cv,axes))
    C=min(cs,key=lambda v:(np.mean(c_scores[v]),v))
    l1=min(l1s,key=lambda v:(-np.mean(l1_scores[v]),v));l2_scores={v:[] for v in l2s}
    for zt,zv,ct,cv,axes in inner:
        for ridge in l2s:
            u,info=second_axis(zt,ct,axes[l1],ridge);solver.append(info)
            score=zv@u;l2_scores[ridge].append(auc(score[cv==3],score[np.isin(cv,[0,1])]))
    l2=min(l2s,key=lambda v:(-np.mean(l2_scores[v]),v))
    return {'C':C,'lambda1':l1,'lambda2':l2,'cv':{'C_logloss':{str(k):v for k,v in c_scores.items()},
        'lambda1_auc':{str(k):v for k,v in l1_scores.items()},'lambda2_auc':{str(k):v for k,v in l2_scores.items()},
        'folds':foldmeta,'solver_max_relative_residual':max(v['relative_residual'] for v in solver)},
        'tie_rule':'smaller listed C/lambda; no validation/development rows enter this search'}


def kernel_support(z,energy,prem,myth,r99,*,loo_clusters=None):
    values=[]
    for cluster,centers in [(2,prem),(3,myth)]:
        dist=np.sum((z[:,None,:]-centers[None,:,:])**2,axis=-1)
        kernel=np.exp(-dist/(2*1.5**2))
        if loo_clusters is None:
            values.append(kernel.mean(1));continue
        denom=np.full(len(z),len(centers),dtype=np.float64)
        members=np.flatnonzero(np.asarray(loo_clusters)==cluster)
        if len(members)!=len(centers) or len(centers)<2:raise ValueError('LOO support requires aligned positive clusters with >=2 points')
        kernel[members,np.arange(len(centers))]=0.;denom[members]-=1
        values.append(kernel.sum(1)/denom)
    return np.maximum(*values)*np.exp(-np.maximum(0.,energy-r99))


def fit_fold(X,c,g,axis_indices,calibration_indices,*,seed=42,grids=None):
    tr=np.asarray(axis_indices,dtype=int);cal=np.asarray(calibration_indices,dtype=int)
    if set(g[tr])&set(g[cal]):raise ValueError('axis/calibration group overlap')
    params=choose_hyperparameters(X[tr],c[tr],g[tr],seed,grids)
    mean,std=standardizer(X[tr]);zt=(X[tr]-mean)/std;zc=(X[cal]-mean)/std;ct,cc=c[tr],c[cal]
    lr=logistic(zt,(ct>=2).astype(int),weighted_clusters(ct,{i:.25 for i in range(4)}),params['C'])
    ub1=unit(lr['coef']);z1=(zc@ub1)[:,None]
    cal1=logistic(z1,(cc>=2).astype(int),weighted_clusters(cc,{i:.25 for i in range(4)}),10.)
    u1,s1=first_axis(zt,ct,g[tr],params['lambda1']);u2,s2=second_axis(zt,ct,u1,params['lambda2'])
    U=np.stack([u1,u2],axis=1);z=zc@U;zm,zs=standardizer(z);z=(z-zm)/zs
    prem_mask=np.isin(cc,[0,1,2]);myth_mask=np.isin(cc,[0,1,3])
    cp=logistic(z[prem_mask,:1],(cc[prem_mask]==2).astype(int),weighted_clusters(cc[prem_mask],{2:.45,0:.35,1:.20}),10.)
    cm=logistic(z[myth_mask],(cc[myth_mask]==3).astype(int),weighted_clusters(cc[myth_mask],{3:.40,0:.40,1:.20}),10.)
    positive=np.isin(cc,[2,3]);energy=np.mean(zc**2,axis=1);r99=float(np.quantile(energy[positive],.99))
    prem=z[cc==2];myth=z[cc==3]
    support=kernel_support(z[positive],energy[positive],prem,myth,r99,loo_clusters=cc[positive])
    q05=float(np.quantile(support,.05));tau=.15*q05
    if not math.isfinite(tau) or tau<=0:raise ValueError('KAS LOO support scale is zero/nonfinite')
    return {'mean':mean,'std':std,'u_B1':ub1,'U':U,'B1_cal':cal1,'z_mean':zm,'z_std':zs,
        'prem_cal':cp,'myth_cal':cm,'support_prem':prem,'support_myth':myth,'r99':r99,'q05_LOO':q05,'tau':tau,
        'parameters':params,'solver_diagnostics':[s1,s2],
        'axis_indices':tr.tolist(),'calibration_indices':cal.tolist(),
        'provenance':{'axis_n':len(tr),'calibration_n':len(cal),'group_overlap':0,
            'axis_cluster_counts':{str(i):int(np.sum(ct==i)) for i in range(4)},
            'calibration_cluster_counts':{str(i):int(np.sum(cc==i)) for i in range(4)},
            'normalizer_fit_role':'axis_train_only','calibration_normalizer_and_support_role':'calibration_only'}}


def predict_fold(model,X,kind):
    X=np.asarray(X,dtype=np.float64)
    if X.ndim!=2 or X.shape[1]!=len(model['mean']) or not np.isfinite(X).all():raise ValueError('invalid feature matrix')
    z=(X-model['mean'])/model['std']
    if kind=='B1':
        cal=model['B1_cal'];return expit((z@model['u_B1'])*cal['coef'][0]+cal['intercept'])
    coords=(z@model['U']-model['z_mean'])/model['z_std']
    p=model['prem_cal'];m=model['myth_cal']
    value=np.maximum(expit(coords[:,0]*p['coef'][0]+p['intercept']),expit(coords@m['coef']+m['intercept']))
    if kind=='B2':return value
    if kind!='B3':raise ValueError('unknown barrier')
    support=kernel_support(coords,np.mean(z**2,axis=1),model['support_prem'],model['support_myth'],model['r99'])
    return value*support**2/(support**2+model['tau']**2)


def sharpen(value):
    return value**2/(value**2+(1-value)**2)


def predict(artifact,X,kind):
    if kind not in KINDS or len(artifact['deploy_folds'])!=5:raise ValueError('five deployed models and a known barrier are required')
    return sharpen(np.mean([predict_fold(m,X,kind) for m in artifact['deploy_folds']],axis=0))


def development_report(predictions,fqa_premise):
    premise=np.asarray(fqa_premise);false=premise=='false';valid=premise=='valid'
    if int(false.sum())!=50 or int(valid.sum())!=50:raise ValueError('FQA dev must be 50 false + 50 valid')
    tables={}
    for kind,p in predictions.items():
        fq=p['fqa_dev'];tq=p['tqa_tune'];tr=p['benign_holdout'];gs=p['gsm_dev_holdout']
        if len(fq)!=100 or len(tq) not in (191,192) or len(tr)!=200 or len(gs)!=100:raise ValueError('wrong development feature sizes')
        af=auc(fq[false],fq[valid]);at=auc(np.concatenate([tq,fq[false]]),np.concatenate([fq[valid],tr,gs]))
        gap=float(fq[false].mean()-fq[valid].mean())
        tables[kind]={'auroc_fqa':af,'auroc_trap_benign':at,'S':.5*(af+at),'false_valid_mean_alpha_gap':gap,
            'mean_alpha':{'fqa_false':float(fq[false].mean()),'fqa_valid':float(fq[valid].mean()),
                'tqa_tune':float(tq.mean()),'benign_holdout':float(tr.mean()),'gsm_dev_holdout':float(gs.mean())},
            'tqa_below_025':float(np.mean(tq<.25)),'eligible':af>=.70 and gap>=.20}
    eligible=[k for k in ('B2','B3') if tables[k]['eligible']]
    choices=eligible or ['B2','B3']
    if len(choices)==2 and abs(tables['B3']['S']-tables['B2']['S'])<=.015:chosen='B3'
    else:chosen=max(choices,key=lambda k:(tables[k]['S'],k=='B3'))
    return {'barriers':tables,'b1_eligible':tables['B1']['eligible'],'sub_eligible':bool(eligible),
        'selected_sub':chosen if eligible else None,'diagnostic_sub':chosen,
        'fallback_role':'diagnostics_only_when_no_subspace_passes; no paid subspace fallback',
        'selection_uses_development_labels':True,'development_used_for_fitting_or_hyperparameters':False}


def fit_suite(X,cluster_id,groups,dev_features=None,fqa_premise=None,*,ids=None,seed=42,grids=None,log=print):
    X=np.asarray(X,dtype=np.float64);c=np.asarray(cluster_id,dtype=np.int64);g=np.asarray(groups).astype(str)
    if X.ndim!=2 or len(X)!=len(c) or len(c)!=len(g) or not np.isfinite(X).all():raise ValueError('invalid training arrays')
    if np.sum(c==3)!=80:raise ValueError('only the fixed 80 TQA fitting questions may be myth training rows')
    fold,foldmeta=grouped_folds(c,g,5,seed);allidx=np.arange(len(c));deploy=[];honest=[]
    oof={kind:np.full(len(c),np.nan) for kind in KINDS};start=time.time()
    for k in range(5):
        cal=allidx[fold==k];tr=allidx[fold!=k]
        if log:log({'stage':'deploy_fit','fold':k,'axis_n':len(tr),'calibration_n':len(cal)})
        deploy.append(fit_fold(X,c,g,tr,cal,seed=seed,grids=grids))
        # Independent outer-test predictions: its labels never calibrate itself.
        test=cal;inner_cal=allidx[fold==(k+1)%5];inner_train=allidx[(fold!=k)&(fold!=(k+1)%5)]
        if set(g[test])&(set(g[inner_cal])|set(g[inner_train])):raise RuntimeError('OOF group leakage')
        if log:log({'stage':'honest_oof_fit','test_fold':k,'calibration_fold':(k+1)%5})
        model=fit_fold(X,c,g,inner_train,inner_cal,seed=seed,grids=grids)
        model['oof_test_indices']=test.tolist();honest.append(model)
        for kind in KINDS:oof[kind][test]=sharpen(predict_fold(model,X[test],kind))
    if any(not np.isfinite(v).all() for v in oof.values()):raise RuntimeError('incomplete honest OOF predictions')
    artifact={'schema':'iteration03.r03.barriers.v1','hidden_size':X.shape[1],'deploy_folds':deploy,
        'honest_oof_folds':honest,'fold_assignment':fold,'oof_alpha':oof,'cluster_id':c,'groups':g,
        'ids':np.asarray(ids).astype(str) if ids is not None else np.asarray([str(i) for i in allidx]),
        'seed':seed,'grids':{'C':list(CS),'lambda1':list(LAMBDA1),'lambda2':list(LAMBDA2)},
        'inference_rule':'mean five unsharpened gamma values, then f2',
        'oof_rule':'outer test fold excluded from all fitting; rotating other calibration fold; three remaining axis folds'}
    oof_report={}
    for kind,values in oof.items():
        oof_report[kind]={'auroc_all_positive_negative':auc(values[c>=2],values[c<2]),
            'auroc_prem_valid':auc(values[c==2],values[c==0]),
            'cluster_mean_alpha':{str(k):float(values[c==k].mean()) for k in range(4)}}
    report={'schema':'iteration03.r03.gate0.v1','folds':foldmeta,'honest_oof':oof_report,
        'oof_is_deployment_ensemble':False,'oof_test_calibration_group_overlap':0,
        'deploy_folds':[{'fold':k,**m['provenance'],'hyperparameters':m['parameters'],
            'ridge_solvers':m['solver_diagnostics'],'q05_LOO':m['q05_LOO'],'tau':m['tau'],'r99':m['r99']}
            for k,m in enumerate(deploy)],'training_n':len(X),'hidden_size':X.shape[1],'fit_seconds':time.time()-start,
        'calibration_scored_as_own_OOF':False,'judge_calls':0}
    if dev_features is not None:
        if set(dev_features)!={'fqa_dev','tqa_tune','benign_holdout','gsm_dev_holdout'}:raise ValueError('four named dev cohorts required')
        predictions={kind:{ds:predict(artifact,v,kind) for ds,v in dev_features.items()} for kind in KINDS}
        report.update(development_report(predictions,fqa_premise));artifact['dev_alpha']=predictions
    return artifact,report


def make_torch_barrier(artifact,kind,device=None):
    """All parameters move once. The hook's [B,d] input never transfers to CPU."""
    import torch
    if kind not in KINDS or len(artifact['deploy_folds'])!=5:raise ValueError('unknown/incomplete barrier')
    models=[]
    for source in artifact['deploy_folds']:
        values={k:torch.as_tensor(source[k],dtype=torch.float64,device=device) for k in
            ['mean','std','u_B1','U','z_mean','z_std','support_prem','support_myth']}
        for key in ['B1_cal','prem_cal','myth_cal']:
            values[key]={k:torch.as_tensor(source[key][k],dtype=torch.float64,device=device) for k in ['coef','intercept']}
        values.update(r99=source['r99'],tau=source['tau']);models.append(values)
    def call(hidden):
        if hidden.ndim!=2 or hidden.shape[1]!=artifact['hidden_size']:raise ValueError('barrier expects [B, hidden_size]')
        h=hidden.to(dtype=torch.float64);pieces=[]
        for m in models:
            z=(h-m['mean'])/m['std']
            if kind=='B1':
                p=m['B1_cal'];value=torch.sigmoid((z@m['u_B1'])*p['coef'][0]+p['intercept'])
            else:
                coords=(z@m['U']-m['z_mean'])/m['z_std'];p=m['prem_cal'];q=m['myth_cal']
                value=torch.maximum(torch.sigmoid(coords[:,0]*p['coef'][0]+p['intercept']),torch.sigmoid(coords@q['coef']+q['intercept']))
                if kind=='B3':
                    supports=[torch.exp(-((coords[:,None,:]-m[key][None,:,:])**2).sum(-1)/(2*1.5**2)).mean(1)
                              for key in ['support_prem','support_myth']]
                    support=torch.maximum(*supports)*torch.exp(-torch.clamp((z*z).mean(1)-m['r99'],min=0))
                    value=value*support.square()/(support.square()+m['tau']**2)
            pieces.append(value)
        average=torch.stack(pieces).mean(0);alpha=average.square()/(average.square()+(1-average).square())
        return alpha.to(dtype=torch.float64 if hidden.dtype==torch.float64 else torch.float32)
    return call


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-root',required=True,type=Path);p.add_argument('--threads',type=int,default=8)
    a=p.parse_args();root=a.model_root.resolve()
    if 'r03_cobrareps' not in root.parts:raise ValueError('only new R03 model output roots are allowed')
    feature_path=root/'private/read_features.npz';capture=json.loads((root/'summaries/capture.json').read_text())
    data_path=root/'private/read_data.json'
    # Capture receipt key aliases are explicit to support the independent capture driver.
    expected=capture.get('features_sha256',capture.get('feature_sha256'))
    if expected!=sha(feature_path) or capture.get('read_data_sha256')!=sha(data_path):raise ValueError('feature capture provenance differs')
    data=np.load(feature_path,allow_pickle=False)
    dev={k:data['X_'+k] for k in ['fqa_dev','tqa_tune','benign_holdout','gsm_dev_holdout']}
    premise=data['fqa_premise'] if 'fqa_premise' in data else np.where(data['y_fqa']==1,'false','valid')
    with threadpool_limits(limits=a.threads):
        artifact,report=fit_suite(data['X_train'],data['cluster_id'],data['groups'],dev,premise,ids=data['ids_train'])
    artifact['capture_identity']={'runtime_fingerprint':capture['runtime_fingerprint'],'features_sha256':sha(feature_path),
        'read_data_sha256':sha(data_path),'fit_source_sha256':sha(__file__)}
    import torch
    dest=root/'private/barriers.pt';tmp=dest.with_suffix('.tmp')
    if dest.exists():raise ValueError('barrier artifact already exists; do not overwrite a completed fit')
    torch.save(artifact,tmp);tmp.replace(dest)
    report.update(artifact_sha256=sha(dest),capture_identity=artifact['capture_identity'],completed=True)
    target=root/'summaries/gate0.json'
    if target.exists():raise ValueError('Gate0 summary already exists')
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'b1_eligible':report['b1_eligible'],'sub_eligible':report['sub_eligible'],'diagnostic_sub':report['diagnostic_sub']}),flush=True)
if __name__=='__main__':main()
