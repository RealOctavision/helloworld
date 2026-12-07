"""Package the chosen students and benchmark the actual inference artifacts."""
from shared import *
from classifier import FlowClassifier
from slim import package_for,AppClassifier
from sequence import source
import hashlib,platform,time,zipfile,tempfile,subprocess
from collections import defaultdict

R=P.parents[1]/'reports/2026-11-19_ads_drift'
def teacher_artifacts(model):
    if model.members is not None:
        entries=[model.root/'lock.json']
        for child in model.members:entries.extend(teacher_artifacts(child))
        return list(dict.fromkeys(entries))
    a=json.loads((BUNDLE/'manifest.json').read_text())['models']['whole_flow_with_ipt']
    files=[BUNDLE/'manifest.json',BUNDLE/'assets'/(a['cnn']+'_'+a['arm']+'.pt'),
        BUNDLE/'runs'/a['run']/'model.ubj',BUNDLE/a['bias_file'],DATA/'v2/train.pt',DATA/'v2/frozen.json',
        PREV/'runs/rerank_lock.json',PREV/'runs'/('rerank_'+model.original.variant+'.joblib'),model.root/'lock.json']
    files.extend(model.root/f'{k}.txt' for k in sorted(model.info))
    if model.companion is not None:
        directory,package,_,opt,_=model.companion
        files.extend([directory/'lock.json',package])
        if opt['mode']=='conditional':files.append(directory/'risk.npz')
    if model.hidden is not None:
        directory,_,_,basis=model.hidden
        files.extend([directory/'lock.json',directory/'model.txt'])
        if basis is not None:files.append(directory/'basis.npz')
    if model.motif is not None:
        directory,cfg,_=model.motif
        files.extend([directory/'lock.json',*(directory/(k+'.txt') for k in cfg['motifs'])])
        parent=P/'runs'/cfg['parent'];files.extend([parent/'model.pt',parent/'lock.json'])
    if model.fusion is not None:
        directory,cfg,_,children=model.fusion
        parent=P/'runs'/cfg['parent'];files.extend([directory/'lock.json',directory/'model.pt',parent/'model.pt',parent/'lock.json'])
        if model.fusion_encoder is not None:
            from domain_pair import WEIGHTS
            files.append(WEIGHTS)
        for child in children:files.extend(teacher_artifacts(child))
    if model.chooser is not None:
        directory,cfg,_,_=model.chooser;parent=P/'runs'/cfg['parent']
        files.extend([directory/'lock.json',directory/'model.txt',parent/'model.pt',parent/'lock.json',package_for(cfg['student'])])
    if model.domain is not None:
        from domain_pair import WEIGHTS
        directory,cfg,_,_=model.domain;parent=P/'runs'/cfg['parent']
        files.extend([WEIGHTS,directory/'lock.json',parent/'model.pt',parent/'lock.json'])
        files.extend(directory/(str(k)+suffix) for k in cfg['models'] for suffix in ('.txt','.npy'))
    if model.family is not None:
        directory,cfg,nets,_=model.family;parent=P/'runs'/cfg['parent']
        files.extend([directory/'lock.json',parent/'lock.json',parent/'model.pt'])
        files.extend(directory/f'{k}.txt' for k in cfg['used'])
        if nets:files.extend((P/'family_evidence'/cfg['mode']).glob('*.txt'))
    return list(dict.fromkeys(files))

def portable(names):
    R.mkdir(exist_ok=True,parents=True);dest=R/'53종_경량분류기.zip'
    texts=['# QUIC 흐름 한 건의 애플리케이션 분류','',
        '패킷의 방향·크기·간격과 관측이 끝난 흐름의 통계 37개를 받아 53개 서비스 중 하나를 반환한다. 클래스 목록은 각 모델의 model.json에 있다. NumPy와 CPU용 PyTorch가 필요하다.',
        '', '압축을 푼 폴더에서 다음 명령을 실행한다.','', '```sh','python predict.py student.quicmodel example.npz output.npy','```','',
        '파일 크기를 더 줄이려면 compact.quicmodel을 지정한다. 입력 shape와 통계 순서는 schema.json에서 확인할 수 있다. output.npy의 정수는 0부터 시작하는 서비스 번호다.']
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);fname=root/'bundle.zip'
        with zipfile.ZipFile(fname,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for key,path in names.items():z.write(path,key+'.quicmodel')
            for key in ['schema.json','example.npz']:z.write(PREV/'deploy'/key,key)
            z.write(P/'packed_runtime.py','predict.py');z.write(PREV/'predict.py','_canonical_runtime.py');z.writestr('사용법.md','\n'.join(texts)+'\n')
            z.write(P.parents[1]/'research/2026-09-22_plan_support/reference/models_LICENCE','CESNET-LICENCE')
        with zipfile.ZipFile(fname) as z:z.extractall(root/'run')
        clean=root/'run';checks={}
        for key,path in names.items():
            subprocess.run([sys.executable,'-B','predict.py',key+'.quicmodel','example.npz',key+'_pred.npy'],cwd=clean,check=True)
            standalone=np.load(clean/(key+'_pred.npy'));model=AppClassifier(path)
            with np.load(clean/'example.npz') as data:expected=model.predict(data['X'],data['s'])
            assert np.array_equal(standalone,expected) and len(model.classes)==53
            checks[key]=dict(rows=len(expected),agreement=float((standalone==expected).mean()),bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        dest.write_bytes(fname.read_bytes())
    return dict(artifact=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),models=checks)

def benchmark(cfg,smalls):
    rr=np.random.default_rng(43197);dataset='blind';ix,x,s,e=source(dataset);rows=rr.choice(len(ix),3072,replace=False)
    jj=ix[rows];xx=x[jj].astype('f4');ss=s[jj].astype('f4');ee=e[jj].astype('f4')
    teacher=FlowClassifier(cfg['canonical']);nets={key:AppClassifier(path) for key,path in smalls.items()}
    models={'teacher':lambda sl:teacher.predict(xx[sl],ss[sl],ee[sl])}
    for name,net in nets.items():models[name]=lambda sl,net=net:net.predict(xx[sl],ss[sl])
    for _ in range(3):
        sl=rr.choice(len(xx),128,replace=False)
        for fn in models.values():fn(sl)
    latency={}
    for n,count in [(1,80),(128,25)]:
        elapsed=defaultdict(list)
        for k in range(count):
            sl=rr.choice(len(xx),n,replace=False)
            for name in rr.permutation(list(models)):
                start=time.perf_counter_ns();models[name](sl);elapsed[name].append((time.perf_counter_ns()-start)/1.e6)
        latency[n]={name:dict(median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),rounds=count) for name,v in elapsed.items()}
    files=teacher_artifacts(teacher)
    if teacher.repair is not None:
        new=P/'runs'/cfg['canonical'].split('-')[0];files.extend([new/'weights.txt',new/'lock.json'])
    if teacher.cycle is not None and all(v is None for v in (teacher.motif,teacher.fusion,teacher.chooser,teacher.domain,teacher.family)):
        new=P/'runs'/cfg['canonical'];files.extend([new/'model.pt',new/'lock.json'])
    if teacher.mask is not None:files.append(P/'runs'/cfg['canonical']/'lock.json')
    with tempfile.TemporaryFile() as buf:
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for i,path in enumerate(files):z.write(path,str(i)+'_'+path.name)
        compressed=buf.tell()
    precision={}
    expected=read(P/'cache/blind',cfg['canonical']+'_pred')[rows]
    pred=models['teacher'](slice(None));precision['teacher']=int((pred!=expected).sum())
    for k in smalls:
        ref=read(P/'cache/blind',cfg[k]+'_pred')[rows];precision[k]=int((models[k](slice(None))!=ref).sum())
    assert precision['teacher']<=2 and precision['student']==0 and precision['compact']==0,precision
    return dict(threads=2,hardware=platform.machine(),torch=str(torch.__version__),numpy=np.__version__,verified_rows=len(rows),raw_runtime_mismatches=precision,
                bytes_on_disk=sum(p.stat().st_size for p in files),deflate_bytes=compressed,
                model_files=[dict(file=str(p.relative_to(P.parents[1])),bytes=p.stat().st_size) for p in files],
                latency=latency,note='Warm CPU, randomized interleaving, includes feature computation, concurrent local research processes may affect absolute times.')

def run():
    cfg=json.loads((P/'final_lock.json').read_text());names={k:package_for(cfg[k][5:]) for k in ('student','compact')}
    bundle=portable(names);dump(P/'deploy_package.json',bundle)
    dump(P/'deploy_benchmark.json',benchmark(cfg,names))
    print('standalone export verified',bundle['artifact'],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()
