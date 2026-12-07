"""Run a locked 53-service shortlist classifier on canonical flow arrays."""
from pathlib import Path
import argparse
import json
import numpy as np
import lightgbm as lgb
from shared import ApplicationClassifier, LABELS, P, setup, shape_features, target_scores
from flights import geometry, ledger, headers
from exchange import aligned
from crossfit import EDGES, extra as rank_features, solve

def flow_features(x,s,e,kind,q=None,ev=None,tls=None):
    f=np.column_stack([geometry(x,s,e),ledger(x,s),aligned(x)])
    f=np.clip(f,-65000,65000).astype('f2').astype('f4')
    if kind=='basic':return f[:,:35]
    if kind=='geometry':return f[:,:-288]
    parts=[f]
    if kind in ('header','tls','masstls'):parts.append(headers(q,ev))
    if kind in ('tls','masstls'):parts.append(tls.astype('f4'))
    if kind in ('mass','masstls'):
        from byte_path import path
        parts.append(path(x).astype('f2').astype('f4'))
    return np.column_stack(parts) if len(parts)>1 else f

def evidence_features(f,z,team,public,rows,i,j):
    cols=[]
    for scores in (z,team,public):
        b=scores[rows];mx=b.max(1)
        cols.extend([b[:,i]-b[:,j],b[:,i]-mx,b[:,j]-mx,np.log(np.exp(b-mx[:,None]).sum(1))])
    return np.column_stack([*cols,f[rows]]).astype('f4')

class FlowClassifier:
    def __init__(self,model=None,original=None):
        if model is None:
            final=P/'final_lock.json'
            model=json.loads(final.read_text())['canonical'] if final.exists() else 'fold_aligned'
        self.repair=None;self.cycle=None;self.mask=None;self.members=None;self.companion=None;self.hidden=None;self.motif=None;self.fusion=None;self.chooser=None;self.domain=None;self.family=None;self.fusion_encoder=None
        if model.startswith('calfamily_'):
            from local_family import load
            path=P/'runs'/model;cfg,nets,heads=load(path);self.family=(path,cfg,nets,heads);model=cfg['parent']
        if model.startswith('domain_'):
            from domain_pair import load
            path=P/'runs'/model;cfg,models,net=load(path);self.domain=(path,cfg,models,net);model=cfg['parent']
        if model.startswith('chooser_'):
            from chooser import load
            path=P/'runs'/model;cfg,net,student=load(path)
            self.chooser=(path,cfg,net,student);model=cfg['parent']
        if model.startswith('fusion_'):
            from multi_view import load
            original=original or ApplicationClassifier()
            path=P/'runs'/model;cfg,net=load(path)
            children=[FlowClassifier('fold_'+m,original) for m in cfg['members']]
            if cfg['mode'] in ('emb','embboth','wireemb','sourcesemb'):
                from domain_pair import encoder
                self.fusion_encoder=encoder()
            self.fusion=(path,cfg,net,children);model=cfg['parent']
        if model.startswith('motif_'):
            from motif import load
            path=P/'runs'/model
            cfg,nets=load(path);self.motif=(path,cfg,nets);model=cfg['parent']
        if model.startswith('hidden_'):
            from hidden_rivals import load
            path=P/'runs'/model;cfg,net,basis=load(path)
            self.hidden=(path,cfg,net,basis);model='fold_'+cfg['anchor']
        if model.startswith('complement_'):
            from complement import load
            from slim import AppClassifier,package_for
            location=P/'runs'/model;cfg,opt,table=load(location)
            self.companion=(location,package_for(cfg['student']),AppClassifier(package_for(cfg['student'])).net,opt,table)
            model='fold_'+cfg['anchor']
        if model.startswith('blend_'):
            self.root=P/'runs'/model;cfg=json.loads((self.root/'lock.json').read_text())
            self.original=original or ApplicationClassifier();self.classes=LABELS
            self.members=[FlowClassifier('fold_'+m,self.original) for m in cfg['members']]
            self.choice=cfg['choice'];self.fields=cfg['feature_kind'];self.info={};return
        if model.startswith('mask_'):
            cfg=json.loads((P/'runs'/model/'lock.json').read_text())
            self.mask=(cfg['mode'],cfg['choice']);model='fold_'+cfg['anchor']
        if model.startswith('cycle_'):
            from cycle_calibration import load_model
            path=P/'runs'/model;cfg=json.loads((path/'lock.json').read_text())
            self.cycle=(load_model(path),cfg['mode'],cfg['choice']);model='fold_'+cfg['anchor']
        if model.startswith('repair_'):
            name,_,metric=model.partition('-');path=P/'runs'/name
            cfg=json.loads((path/'lock.json').read_text())
            self.repair=(lgb.Booster(model_file=str(path/'weights.txt')),cfg['balanced' if metric=='balanced' else 'choice'],cfg['scores_only'])
            model='fold_'+cfg['anchor']
        if not model.startswith('fold_'):raise ValueError('Expected a trained shortlist classifier name')
        name,_,metric=model[5:].partition('-')
        self.root=P/'runs'/('fold_'+name)
        cfg=json.loads((self.root/'lock.json').read_text())
        self.fields=cfg.get('feature_kind',name);self.choice=cfg['balanced' if metric=='balanced' else 'choice']
        self.info={v['key']:v['minor']/(v['minor']+120) for v in cfg['models']}
        self.loaded={};self.original=original or ApplicationClassifier();self.classes=LABELS

    def batch(self,x,s,e,q,events,tls,context=None,return_delta=False,return_top_scores=False):
        if context is None:
            team,pub,n=self.original.components(x,s,e)
            _,b=target_scores(team,pub,n,shape_features(x,s,e),self.original)
        else:team,pub,b=context
        pred=b.argmax(1);top=np.argsort(-b,axis=1,kind='stable')[:,:4]
        z=np.take_along_axis(b,top,axis=1);z-=z[:,:1];rows=np.flatnonzero(z[:,1]>-8)
        if self.chooser is not None and not return_top_scores and not return_delta:
            from chooser import direct
            prior=self.batch(x,s,e,q,events,tls,(team,pub,b),return_top_scores=True)
            return direct(x,s,b,team,pub,top,prior,*self.chooser[1:])
        if self.companion is not None and not return_delta:
            from complement import logits,select
            location,pack,net,opt,table=self.companion
            delta=self.batch(x,s,e,q,events,tls,(team,pub,b),True)
            return select(b,delta,logits(net,x,s),opt,table)
        if not len(rows):return z if return_top_scores else np.zeros_like(z) if return_delta else pred
        if self.hidden is not None and not return_delta:
            from hidden_state import hidden
            from hidden_rivals import direct
            path,cfg,net,basis=self.hidden
            delta=self.batch(x,s,e,q,events,tls,(team,pub,b),True)
            h=hidden(self.original.public,x[rows],s[rows],e[rows]) if basis is not None else None
            pred[rows]=direct([v[rows] for v in (b,team,pub)],delta[rows],h,cfg,net,basis)
            return pred
        if self.members is not None:
            from blend import combine
            parts=[m.batch(x,s,e,q,events,tls,(team,pub,b),True) for m in self.members]
            opt=self.choice;delta=combine(parts,opt['weights'],opt['uncert'])
            return top[np.arange(len(top)),(z+opt['gain']*delta).argmax(1)]
        t=top[rows];zz=z[rows];graphs=[[] for _ in range(4)]
        f=flow_features(x[rows],s[rows],e[rows],self.fields,q[rows] if q is not None else None,
            events[rows] if events is not None else None,tls[rows] if tls is not None else None)
        d=np.zeros((len(rows),6),'f4');strength=np.zeros_like(d)
        for ed,(l,r) in enumerate(EDGES):
            ii=np.flatnonzero(zz[:,r]>-11);left=t[ii,l];right=t[ii,r]
            for store,val in zip(graphs,[np.minimum(left,right)*53+np.maximum(left,right),ii,np.full(len(ii),ed),np.where(left<right,1,-1)]):
                store.append(val)
        keys,loc,col,sgn=map(np.concatenate,graphs)
        for k in np.unique(keys):
            if k not in self.info:continue
            if k not in self.loaded:self.loaded[k]=lgb.Booster(model_file=str(self.root/f'{k}.txt'))
            selected=keys==k;ix=loc[selected];edges=col[selected];direction=sgn[selected];i,j=divmod(int(k),53)
            raw=evidence_features(f,b[rows],team[rows],pub[rows],ix,i,j)
            raw=np.column_stack([raw,rank_features(zz,ix,edges,direction)]).astype('f4')
            d[ix,edges]=direction*self.loaded[k].predict(raw,raw_score=True,num_threads=1)
            strength[ix,edges]=self.info[k]
        if self.mask is not None:
            from graph_ablation import change
            mode,opt=self.mask;de=change(t,zz,d,strength,mode,opt['reg'])
            pred[rows]=t[np.arange(len(rows)),(zz+opt['w']*de).argmax(1)]
            return pred
        de=solve((rows,t,zz,d,strength),self.choice['rule'],self.choice['reg'])
        residual=self.choice['w']*de
        if return_delta:
            out=np.zeros_like(z);out[rows]=residual;return out
        if self.cycle is not None:
            from cycle_calibration import solve_np
            adjusted=solve_np(*self.cycle,t,zz,d,strength,zz+residual)
            if return_top_scores:
                result=z.copy();result[rows]=adjusted;return result
            pred[rows]=t[np.arange(len(rows)),adjusted.argmax(1)]
            if self.motif is not None:
                from motif import modify
                pred[rows]=modify(t,adjusted,x[rows],*self.motif[1:])
            if self.domain is not None:
                from domain_pair import direct
                pred[rows]=direct(x[rows],t,adjusted,*self.domain[1:])
            if self.family is not None:
                from local_family import direct
                pred[rows]=direct(x[rows],s[rows],t,adjusted,*self.family[1:])
            if self.fusion is not None:
                from multi_view import direct
                _,cfg,net,children=self.fusion
                other=[m.batch(x,s,e,q,events,tls,(team,pub,b),True)[rows] for m in children]
                head=(q[rows],events[rows],tls[rows]) if 'wire' in cfg['mode'] else None
                pred[rows]=direct(t,zz,adjusted,other,cfg,net,x[rows],s[rows],self.fusion_encoder,head,[b[rows],team[rows],pub[rows]])
        elif self.repair is None:
            pred[rows]=t[np.arange(len(rows)),(zz+residual).argmax(1)]
        else:
            from repair import vectors
            net,opt,scores_only=self.repair
            candidates,inputs,lifted=vectors(b[rows],team[rows],pub[rows],residual,None if scores_only else f)
            delta=net.predict(inputs,raw_score=True,num_iteration=opt['trees'],num_threads=1)
            pred[rows]=candidates[np.arange(len(rows)),(lifted+opt['w']*delta).argmax(1)]
        return pred

    def predict(self,X,s,extra,header=None,events=None,tls_type=None,batch_size=512):
        X,s,extra=map(np.asarray,(X,s,extra))
        dependencies=[self.fields]+([m.fields for m in self.fusion[3]] if self.fusion else [])
        if X.ndim!=3 or X.shape[1:]!=(3,30) or s.shape!=(len(X),37) or extra.shape!=(len(X),6) or batch_size<1:
            raise ValueError('Expected X [N,3,30], s [N,37], extra [N,6] and a positive batch size')
        if any(kind in ('header','tls','masstls') for kind in dependencies):
            if header is None or events is None or np.shape(header)!=(len(X),9) or np.shape(events)!=(len(X),30):
                raise ValueError('This model requires aligned QUIC header summaries [N,9] and event flags [N,30]')
        if any(kind in ('tls','masstls') for kind in dependencies) and (tls_type is None or np.shape(tls_type)!=(len(X),42)):
            raise ValueError('This model requires the 42 whitelisted TLS type features from restore_fields.tls_profile')
        result=np.empty(len(X),'u1')
        for start in range(0,len(X),batch_size):
            sl=slice(start,start+batch_size);x=np.ascontiguousarray(X[sl],dtype='f4');ss=np.asarray(s[sl],'f4');e=np.asarray(extra[sl],'f4')
            if not (np.isfinite(x).all() and np.isfinite(ss).all() and np.isfinite(e).all() and (ss>=0).all() and (e>=0).all()
                  and np.isin(x[:,1],[-1,0,1]).all() and ((x[:,0]>=0)&(x[:,0]<=65000)).all()
                  and ((x[:,2]>=0)&(x[:,2]<=1500)&(x[:,2]==np.floor(x[:,2]))).all()):
                raise ValueError('Invalid canonical packet or flow statistics')
            features=[np.asarray(v[sl]) if v is not None else None for v in (header,events,tls_type)]
            result[sl]=self.batch(x,ss,e,*features)
        return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,help='NPZ with X, s, extra and any required header columns')
    parser.add_argument('output',type=Path,help='Output NPY of 53-class indices')
    parser.add_argument('--model',default=None);args=parser.parse_args();setup(2)
    model=FlowClassifier(args.model)
    with np.load(args.input,allow_pickle=False) as batch:
        inputs={k:batch[k] for k in ('X','s','extra','header','events','tls_type') if k in batch}
        pred=model.predict(**inputs)
    np.save(args.output,pred)
