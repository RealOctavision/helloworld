"""AC strict profile-evidence admission; frozen AB-plus-AB-observed novelty exclusions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
N_HERE=HERE.parent/'2026-10-04_independent_environment_probe'
O_HERE=HERE.parent/'2026-10-04_independent_environment_development'
Q_HERE=HERE.parent/'2026-10-04_known_endpoint_readiness'
N_PARSER_SHA='c51b99eecd6095a0a0faa2a6d8f67f48446aa4a71ca929e61ce33e7aece01d92'
EXCLUDED=['train','finaltest']
PREFLIGHT_EXCLUDED=['train','development','finaltest']
read=lambda p:json.loads(Path(p).read_text())
relative=lambda p:str(Path(p).resolve().relative_to(ROOT))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def array_sha(x,dtype='<i4'):return hashlib.sha256(np.ascontiguousarray(x,dtype=dtype).tobytes()).hexdigest()
def contains(sorted_hashes,value):
    key=np.bytes_(value);i=int(np.searchsorted(sorted_hashes,key))
    return i<len(sorted_hashes) and sorted_hashes[i]==key


def novelty_reasons(sid,pcap,raw,normalized,registry,seen):
    reasons=[]
    if sid in registry['capture_ids'] or pcap in registry['pcaps']:reasons.append('prior_capture_ID_or_PCAP')
    if contains(registry['raw500'],raw):reasons.append('prior_raw500')
    if contains(registry['normalized'],normalized):reasons.append('prior_normalized')
    if sid in seen['capture_ids'] or pcap in seen['pcaps']:reasons.append('within_batch_capture_ID_or_PCAP')
    if raw in seen['raw500']:reasons.append('within_batch_raw500')
    if normalized in seen['normalized']:reasons.append('within_batch_normalized')
    return reasons



def profile_evidence(client,case,design):
    """Require registered overrides, effective navigator evidence, and actual main request headers."""
    expected=design['client_profiles'][case['client_profile']]
    ua=expected['user_agent_override'];metrics=expected['device_metrics_override'];metadata=ua['userAgentMetadata']
    expected_commands=[(method,expected[key]) for method,key in [
        ('Emulation.setUserAgentOverride','user_agent_override'),
        ('Emulation.setDeviceMetricsOverride','device_metrics_override'),
        ('Emulation.setTouchEmulationEnabled','touch_emulation')]]
    commands=client.get('profile_commands',[]);timings=client.get('timings_ms',{})
    exact_commands=len(commands)==3 and all(row.get('method')==method and row.get('params')==params
        and row.get('acknowledged') is True for row,(method,params) in zip(commands,expected_commands))
    chronology=[row.get('ack_ms') for row in commands]+[timings.get(key) for key in ['profile_verified','controller_ready','navigation_start']]
    chronology_ok=len(chronology)==6 and all(isinstance(v,(int,float)) and not isinstance(v,bool)
        and math.isfinite(v) and v>=0 for v in chronology)
    chronology_ok=chronology_ok and chronology==sorted(chronology)
    effective=dict(userAgent=ua['userAgent'],platform=ua['platform'],devicePixelRatio=metrics['deviceScaleFactor'],
        maxTouchPoints=expected['touch_emulation'].get('maxTouchPoints',0) if expected['touch_emulation']['enabled'] else 0,
        screenWidth=metrics['screenWidth'],screenHeight=metrics['screenHeight'])
    pre=client.get('pre_navigation_profile',{});post=client.get('post_navigation_profile',{})
    hints=post.get('userAgentData') or {};actual_metadata=dict(hints.get('highEntropy') or {})
    actual_metadata.update(mobile=hints.get('mobile'),platform=hints.get('platform'))
    header_rows=client.get('main_request_headers',[])
    roots=[row for row in header_rows if row.get('source')=='Network.requestWillBeSent'
        and row.get('root_frame') is True and row.get('url')==case['url']]
    root_ids={row.get('request_id') for row in roots if row.get('request_id')}
    outgoing=[row for row in header_rows if row.get('source')=='Network.requestWillBeSentExtraInfo']
    required_headers={'user-agent':ua['userAgent'],'sec-ch-ua-mobile':'?1' if metadata['mobile'] else '?0',
        'sec-ch-ua-platform':json.dumps(metadata['platform'])}
    optional_headers={name:json.dumps(metadata[key]) for name,key in [
        ('sec-ch-ua-arch','architecture'),('sec-ch-ua-model','model'),
        ('sec-ch-ua-bitness','bitness'),('sec-ch-ua-platform-version','platformVersion')] if key in metadata}
    if 'wow64' in metadata:optional_headers['sec-ch-ua-wow64']='?1' if metadata['wow64'] else '?0'
    if 'formFactors' in metadata:optional_headers['sec-ch-ua-form-factors']=', '.join(json.dumps(v) for v in metadata['formFactors'])
    return dict(
        profile_name_and_pair=client.get('client_profile')==case['client_profile'] and client.get('pair_id')==case['pair_id'],
        exact_settings=client.get('profile_settings')==expected,
        runtime_profile_origin=all(client.get('browser',{}).get('version',{}).get(key)==design['profile_derivation'][field]
            for key,field in [('product','runtime_product'),('userAgent','runtime_original_user_agent')]),
        applied_before_navigation=client.get('profile_applied_before_navigation') is True,
        navigation_after_profile=client.get('navigation_started_after_profile') is True,
        exact_acknowledged_commands=exact_commands,acknowledged_before_navigation=chronology_ok,
        pre_navigation_effective_profile=all(pre.get(key)==value for key,value in effective.items()) and pre.get('href')=='about:blank',
        post_navigation_effective_profile=all(post.get(key)==value for key,value in effective.items()),
        post_navigation_secure_target=post.get('secureContext') is True and urlsplit(post.get('href','')).hostname==case['host'],
        secure_page_client_hints=bool(hints) and all(actual_metadata.get(key)==value for key,value in metadata.items()),
        main_request_headers_controller_verified=client.get('main_request_profile_headers_verified') is True,
        actual_main_request_headers=bool(root_ids) and bool(outgoing) and all(row.get('root_frame') is True
            and row.get('request_id') in root_ids and all(row.get('headers',{}).get(key)==value for key,value in required_headers.items()) for row in outgoing),
        available_high_entropy_headers_exact=all(all(row.get('headers',{}).get(key)==value
            for key,value in optional_headers.items() if key in row.get('headers',{})) for row in outgoing))


def pair_coverage(sessions):
    result=[]
    for pair_id in dict.fromkeys(row['pair_id'] for row in sessions):
        members=[row for row in sessions if row['pair_id']==pair_id]
        admitted=[row for row in members if row['status']=='admitted_development']
        result.append(dict(pair_id=pair_id,service=members[0]['service'],known=members[0]['known'],
            repetition=members[0]['repetition'],registered_sessions=2,admitted_sessions=len(admitted),
            complete=len(admitted)==2,capture_ids={row['client_profile']:row['capture_id'] for row in members},
            missing_profiles=[row['client_profile'] for row in members if row['status']!='admitted_development']))
    return dict(registered_pairs=len(result),complete_pairs=sum(row['complete'] for row in result),
        incomplete_pairs=sum(not row['complete'] for row in result),pairs=result)


def prepare(base,design_sha,reuse_exports=False):
    assert sha(N_HERE/'prepare_cloud_preflight.py')==N_PARSER_SHA
    spec=importlib.util.spec_from_file_location('AC_pinned_N_admission',N_HERE/'prepare_cloud_preflight.py')
    n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)
    sys.path.insert(0,str(Q_HERE));import label_contract
    base=base.resolve();design_path=HERE/'design.json';assert sha(design_path)==design_sha
    design=read(design_path);assert design['status']=='registered_before_any_AC_capture_or_score'
    assert design['stage']=='AC_small_paired_mobile_emulation'
    for path,digest in design['sources_sha256'].items():assert sha(ROOT/path)==digest,path
    for path,digest in n.PINNED.items():assert sha(ROOT/path)==digest,path
    plan_path,manifest_path=base/'plan.json',base/'capture_manifest.json';plan,manifest=read(plan_path),read(manifest_path)
    assert plan['status']=='registered_before_any_capture' and manifest['status']=='collection_finished_admission_pending'
    assert manifest['plan_sha256']==sha(plan_path) and plan['design_sha256']==design_sha
    assert plan['stage']==design['stage'] and plan['cohort_role']=='development'
    assert plan['registered_cohort_role']==design['cohort_role']
    assert plan['all_N_Q_preflight_excluded_from']==PREFLIGHT_EXCLUDED and plan['excluded_from']==EXCLUDED
    assert plan['model_inference_permitted'] is manifest['model_inference_permitted'] is False
    assert plan['new_model_forwards']==manifest['new_model_forwards']==0
    assert plan['capture']==dict(filter='udp port 443',max_packets=40000,buffer_kib=65536,snaplen=0,
        promiscuous=False,immediate_mode=True,packet_buffered=True,controller_timeout_s=40,attempts_per_session=1)
    assert plan['environment']['container_image'] is None
    assert plan['environment']['capture_uid']==0 and plan['environment']['controller_uid']==65534
    assert plan['environment']['interface'] and plan['environment']['interface']!='any'
    planned={row['id']:row for row in plan['sessions']}
    assert len(planned)==len(plan['sessions'])==len(design['sessions'])==24
    assert [r['id'] for r in plan['sessions']]==[r['id'] for r in design['sessions']]
    assert [r['order'] for r in plan['sessions']]==list(range(1,25))
    for actual,registered in zip(plan['sessions'],design['sessions']):
        assert all(actual.get(k)==v for k,v in registered.items())
        assert actual['id']==actual['session_id']==Path(actual['folder']).name
        assert actual['split']=='development' and actual['observation_ms']==10000 and actual['model_inference_permitted'] is False
        assert actual['host']==urlsplit(actual['url']).hostname
    expected_cells=Counter((r['service'],r['client_profile']) for r in planned.values())
    allocation=design['allocation']
    assert allocation['known_services']==['youtube','instagram'] and allocation['outside_services']==['python','bing']
    assert expected_cells==Counter({(service,profile):3 for service in allocation['known_services']+allocation['outside_services']
        for profile in ['desktop','mobile_emulation']})
    assert all(row['mode']=='fullpage' for row in planned.values())
    assert len({row['pair_id'] for row in planned.values()})==12
    for pair_id in {row['pair_id'] for row in planned.values()}:
        pair=[row for row in planned.values() if row['pair_id']==pair_id]
        assert len(pair)==2 and {row['client_profile'] for row in pair}=={'desktop','mobile_emulation'}
        assert len({(row['service'],row['repetition']) for row in pair})==1
    sources={plan_path,manifest_path,design_path,Path(__file__),N_HERE/'prepare_cloud_preflight.py',Q_HERE/'label_contract.py'}
    sources.update(ROOT/name for name in design['sources_sha256']);sources.update(ROOT/name for name in n.PINNED)
    for name,digest in plan['metadata_hashes'].items():
        assert Path(name).name==name
        path=base/'metadata'/name;assert sha(path)==digest; sources.add(path)
    identities=[('design_sha256','design.json',design_path),
        ('capture_script_sha256','run_cloud_development.py',HERE/'run_cloud_development.py'),
        ('controller_sha256','controller_client_profile.cjs',HERE/'controller_client_profile.cjs'),
        ('reused_O_runner_sha256','O_run_cloud_development.py',O_HERE/'run_cloud_development.py'),
        ('N_authorization_sha256','sandbox_authorization.json',N_HERE/'sandbox_authorization.json')]
    for key,name,local in identities:assert sha(base/'metadata'/name)==sha(local)==plan[key]
    n_plan=N_HERE/'cloud_receipts/preflight_capture/plan.json'
    assert sha(base/'metadata/N_capture_plan.json')==sha(n_plan)
    assert sha(base/'metadata/N_run_cloud_preflight.py')==sha(N_HERE/'run_cloud_preflight.py')
    assert plan['tools']==read(n_plan)['tools']
    assert sha(base/'metadata/N_sandbox_cdp_smoke.json')==plan['N_smoke_receipt_sha256']
    smoke_path=base/'metadata/sandbox_refresh_sandbox_cdp_smoke.json';assert sha(smoke_path)==plan['smoke_receipt_sha256']
    smoke=read(smoke_path)
    assert smoke['status']=='diagnostics_complete' and smoke['uid']==smoke['euid']==65534
    assert smoke['browser_exit']==dict(code=0,signal=None) and smoke['public_navigation_count']==0
    assert smoke['browser']['executable']==plan['tools']['chrome']['path']
    page=smoke['sandbox_page'];assert page['readyState']=='complete' and page['href'].startswith('chrome://sandbox')
    values=dict(line.split('\t',1) for line in page['body'].splitlines() if '\t' in line)
    required={'Layer 1 Sandbox':'Namespace','PID namespaces':'Yes','Network namespaces':'Yes','Seccomp-BPF sandbox':'Yes','Seccomp-BPF sandbox supports TSYNC':'Yes'}
    assert all(values.get(k)==v for k,v in required.items())
    classes=read(ROOT/'experiments/2026-10-03_input_contract/frozen_protocol.json')['class_order']
    assert plan['label_contract_version']==design['label_contract_version']==label_contract.VERSION
    registry_path=HERE/'novelty_registry.json';frozen=read(registry_path);registry_data=ROOT/frozen['registry_data_path']
    assert frozen['status']=='frozen_before_AC_admission_and_model_readout'
    assert not frozen['reserved_inputs_opened'] and not frozen['reserved_labels_opened']
    assert sha(registry_data)==frozen['registry_data_sha256']
    for path,digest in plan['novelty_registry_sources_sha256'].items():assert sha(ROOT/path)==digest
    assert plan['novelty_registry_sources_sha256'][relative(registry_path)]==sha(registry_path)
    assert plan['novelty_registry_sources_sha256'][relative(registry_data)]==sha(registry_data)
    assert datetime.fromisoformat(frozen['frozen_utc'])<=datetime.fromisoformat(plan['registered_utc'])
    sources.update([registry_path,registry_data])
    with np.load(registry_data,allow_pickle=False) as z:
        registry=dict(raw500=z['raw500'],normalized=z['normalized'],capture_ids=set(z['capture_ids'].tolist()),pcaps=set(z['pcap_sha256'].astype(str).tolist()))
    seen={key:set() for key in ['raw500','normalized','capture_ids','pcaps']}
    received={row['id']:row for row in manifest['sessions']}
    assert len(received)==len(manifest['sessions']) and set(received)<=set(planned)
    output=HERE/'admitted_data';output.mkdir(exist_ok=False)
    sessions,rows,tensors=[],[],[]
    for sid,case in planned.items():
        run=received.get(sid);reasons=[];checks={};novelty=[]
        session=dict(capture_id=sid,split='development',service=case['service'],mode=case['mode'],
            repetition=case['repetition'],order=case['order'],client_profile=case['client_profile'],pair_id=case['pair_id'],pair_order=case['pair_order'],within_pair_order=case['within_pair_order'],known=case['known'],url=case['url'],
            pinned_ipv4=case['pinned_ipv4'],status='excluded',reasons=reasons,technical_reasons=reasons,
            novelty_reasons=novelty,excluded_from=EXCLUDED,model_scored=False)
        sessions.append(session)
        if run is None:reasons.append('registered_session_not_recorded');continue
        if any(run.get(k)!=v for k,v in case.items()):reasons.append('capture_departed_from_registered_session')
        session['collector_errors']=run.get('errors',[]);reasons.extend('collector:'+str(x) for x in run.get('errors',[]))
        if case['pinned_ipv4'] is None:reasons.append('dns_failed_before_capture');continue
        folder,hashes=base/sid,run.get('hashes',{})
        for name in ['capture.pcap','capture.log','client.json','netlog.json','controller.log','client-exit.txt','browser-stderr.txt']:
            if name not in hashes:reasons.append('required_capture_hash_missing:'+name)
        for name,expected in hashes.items():
            path=folder/name
            if Path(name).name!=name or not path.is_file() or sha(path)!=expected:reasons.append('missing_or_changed_capture_file:'+name)
            else:sources.add(path)
        receipt=folder/'capture_receipt.json'
        if not receipt.is_file():reasons.append('cloud_collector_receipt_missing')
        else:
            sources.add(receipt)
            if read(receipt)!=run:reasons.append('cloud_collector_receipt_differs_from_manifest')
        if any(reason.startswith(('missing_','required_','cloud_','capture_departed')) for reason in reasons):continue
        try:
            counts = n.capture_counts(folder / 'capture.log')
            quality = counts['captured'] is not None and 0 < counts['captured'] < 40000 and counts['captured'] == counts['received'] and counts['dropped'] == 0
            clean = run.get('capture_shutdown', {}).get('returncode') == 0
            checks.update(capture_counts=counts, capture_counts_equal_receipt=counts == run.get('counts'),
                capture_quality=quality, capture_exit_clean=clean,
                capture_quality_receipt_exact=run.get('capture_quality_ok') == (quality and clean))
            reasons.extend(key + '_failed' for key in ['capture_counts_equal_receipt', 'capture_quality',
                'capture_exit_clean', 'capture_quality_receipt_exact'] if not checks[key])
            expected_command = [plan['tools']['tcpdump']['path'], '--immediate-mode', '-B', '65536', '-i',
                plan['environment']['interface'], '-p', '-n', '-s', '0', '-c', '40000', '-U', '-Z', 'root',
                '-w', case['folder'] + '/capture.pcap', 'udp port 443']
            if run.get('capture_command') != expected_command:
                reasons.append('capture_command_differs_from_registered_settings')
            if int((folder / 'client-exit.txt').read_text().strip()) != run.get('controller_returncode'):
                reasons.append('controller_exit_receipt_mismatch')
            client = read(folder / 'client.json')
            checks.update(client_status=client.get('status'), observed_ms=client.get('observed_ms'),
                          fetch_counts=client.get('counts'), browser_exit=client.get('browser', {}).get('exit'))
            reasons.extend(n.controller_reasons(client, case, run.get('controller_returncode')))
            profile_checks=profile_evidence(client,case,design)
            checks['client_profile']=profile_checks
            reasons.extend('client_profile:'+key for key,passed in profile_checks.items() if not passed)
            if client.get('controller_uid') != run.get('controller_uid') or run.get('controller_uid') != 65534:
                reasons.append('controller_uid_receipt_mismatch')
            if run.get('controller_gid') != 65534 or run.get('supplementary_groups') != []:
                reasons.append('controller_gid_receipt_mismatch')
            if client.get('browser', {}).get('executable') != plan['tools']['chrome']['path']:
                reasons.append('browser_executable_receipt_mismatch')
            proof = n.main_evidence(folder / 'netlog.json', case['url'])
            session['main_evidence'] = proof
            reasons.extend(n.exact_main_reasons(proof, case))
            session['checks'] = checks
            if reasons:
                continue
            tensor, prefix, export = n.export_and_prefix(folder, proof, reuse_exports)
            host = proof['session_hosts'][0]
            assert host == case['host'] and proof['certificate_verified']
            label=label_contract.resolve(host)
            assert label['version']==label_contract.VERSION and label==case['label_evidence']
            if case['known']:
                assert label['status']=='unique_explicit_service' and label['resolved_tag']==case['service']
                assert classes.index(case['service'])==case['expected_class_index']
            else:
                assert case['expected_class_index']==-1 and case['service'] not in classes
                assert not any(tag in classes for tag in label['raw_candidates'])
            raw_digest=array_sha(tensor);normalized_digest=array_sha(n.r.runner.clip(tensor[None])[0],'<f4')
            novelty.extend(novelty_reasons(sid,hashes['capture.pcap'],raw_digest,normalized_digest,registry,seen))
            session.update(technical_admission_passed=True,prefix_evidence=prefix,label_evidence=label,
                export_receipt=export,raw500_tensor_sha256=raw_digest,normalized_input_sha256=normalized_digest)
            sources.update([folder/'exporter.txt',folder/'export_receipt.json',folder/'main_ipv4_tuple.pcap'])
            if novelty:continue
            path=output/(sid+'_500ms.npy');np.save(path,tensor)
            row=dict(id=sid+':main_document:'+str(proof['session_id']),capture_id=sid,split='development',
                service=case['service'],known=case['known'],y=case['expected_class_index'],mode=case['mode'],
                workload=case['workload'],role='main_document',host=host,repetition=case['repetition'],order=case['order'],
                client_profile=case['client_profile'],pair_id=case['pair_id'],pair_order=case['pair_order'],within_pair_order=case['within_pair_order'],
                netlog_session_id=proof['session_id'],source_npy=relative(path),input_sha256=sha(path),
                raw500_tensor_sha256=raw_digest,normalized_input_sha256=normalized_digest,label_evidence=label,
                original_domain_candidates=n.r.domain_candidates(host),
                tuple={key:proof[key] for key in ['client_ip','client_port','server_ip','server_port']},
                label_basis='Registered AC Q explicit-service-before-background contract and exact certified HTTP3 200 main endpoint with stable peer tuple; never model-derived',
                novelty_passed=True,excluded_from=EXCLUDED,model_scored=False,**prefix)
            rows.append(row);tensors.append(tensor);sources.add(path)
            seen['capture_ids'].add(sid);seen['pcaps'].add(hashes['capture.pcap']);seen['raw500'].add(raw_digest);seen['normalized'].add(normalized_digest)
            session['status']='admitted_development'
        except (OSError,ValueError,TypeError,KeyError,IndexError,AssertionError,subprocess.SubprocessError) as exc:
            reasons.append('admission_error:'+type(exc).__name__+':'+str(exc))
    # Keep technical order and the registered novelty reason order, never sort by a score.
    for s in sessions:
        s['technical_reasons']=list(dict.fromkeys(s['technical_reasons']))
        s['novelty_reasons']=list(dict.fromkeys(s['novelty_reasons']))
        s['reasons']=s['technical_reasons']+s['novelty_reasons']
        s.setdefault('technical_admission_passed',False)
    X=np.stack(tensors).astype(np.int32) if tensors else np.empty((0,3,30),dtype=np.int32)
    np.savez_compressed(output/'inputs.npz',X=X,y=np.asarray([r['y'] for r in rows],dtype=np.int64))
    admitted_cells=Counter((r['service'],r['client_profile']) for r in rows)
    cells={s+'/'+m:dict(registered=count,admitted=admitted_cells[(s,m)],missing=count-admitted_cells[(s,m)]) for (s,m),count in expected_cells.items()}
    result=dict(status='cloud_development_admission_frozen',completed_utc=datetime.now(timezone.utc).isoformat(),
        registered_sessions=24,recorded_sessions=len(received),admitted_sessions=len(rows),full_cohort_complete=len(rows)==24,
        cohort_status='complete' if len(rows)==24 else 'partial',cells=cells,pair_coverage=pair_coverage(sessions),
        missing_or_failed_sessions=[{key:s[key] for key in ['capture_id','service','mode','client_profile','pair_id','reasons','technical_reasons','novelty_reasons']} for s in sessions if s['status']!='admitted_development'],
        plan_path=relative(plan_path),plan_sha256=sha(plan_path),capture_manifest_path=relative(manifest_path),
        capture_manifest_sha256=sha(manifest_path),design_sha256=design_sha,class_order=classes,
        input_count=len(rows),raw500_array_sha256=array_sha(X),normalized_array_sha256=array_sha(n.r.runner.clip(X),'<f4') if len(X) else array_sha(np.empty((0,3,30),np.float32),'<f4'),
        inputs_path=relative(output/'inputs.npz'),inputs_sha256=sha(output/'inputs.npz'),rows=rows,sessions=sessions,
        new_fits=0,new_model_forwards=0,calibrations=0,registered_known_sessions=12,registered_outside_sessions=12,
        admitted_known_sessions=sum(r['known'] for r in rows),admitted_outside_sessions=sum(not r['known'] for r in rows),
        novelty_registry_path=relative(registry_path),novelty_registry_sha256=sha(registry_path),novelty_registry_data_sha256=sha(registry_data),
        novelty=dict(technical_passed=sum(s['technical_admission_passed'] for s in sessions),
            technically_excluded=sum(not s['technical_admission_passed'] for s in sessions),
            novelty_excluded=sum(bool(s['novelty_reasons']) for s in sessions),
            reason_counts=dict(Counter(reason for s in sessions for reason in s['novelty_reasons'])),
            prior_capture_ids=frozen['prior_capture_ids'],prior_pcap_hashes=frozen['prior_pcap_hashes'],
            observed_unique_raw500=frozen['unique_raw500'],observed_unique_normalized=frozen['unique_normalized'],
            within_batch_first_admissible_by_registered_order=True,conservative_exact_equality_exclusion=True,
            reserved_inputs_opened=False,reserved_labels_opened=False),
        cloud_collector=dict(environment=plan['environment'],tools=plan['tools'],capture=plan['capture'],
            capture_script_sha256=plan['capture_script_sha256'],controller_sha256=plan['controller_sha256']),
        accuracy_evaluated=False,model_inference_performed=False,excluded_from=EXCLUDED,admission_frozen_before_model_scores=True,
        final_test_opened=False,policy_adopted=False,source_sha256={relative(path):sha(path) for path in sorted(sources)},
        interpretation='Paired fresh desktop/mobile-emulation development sessions; all registered attempts and incomplete pairs retained. This is a composite browser-profile diagnostic, not physical mobile traffic, an independent environment, or a model-quality test.')
    n.write(output/'input_manifest.json',result);n.write(HERE/'admission.json',result)
    print(json.dumps({key:result[key] for key in ['status','admitted_sessions','full_cohort_complete','novelty','new_model_forwards']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('capture_directory',type=Path)
    parser.add_argument('--design-sha',required=True);parser.add_argument('--reuse-exports',action='store_true');args=parser.parse_args()
    prepare(args.capture_directory,args.design_sha,args.reuse_exports)
