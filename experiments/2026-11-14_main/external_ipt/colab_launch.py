import pathlib,tarfile,subprocess,sys,json
root=pathlib.Path('/content/external_ipt')
assert not root.exists(), 'Preserve prior run; do not start a duplicate'
root.mkdir()
with tarfile.open('/content/external_ipt_bundle.tar.gz') as t:t.extractall(root,filter='data')
log=(root/'job.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(root/'run.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'pid').write_text(str(p.pid))
print(json.dumps(dict(pid=p.pid,root=str(root))))
