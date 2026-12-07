from pathlib import Path
import json,hashlib,zipfile,base64,gzip,torch
root=Path('/content/quic_autoloop_20261001')
receipts=json.loads(gzip.decompress(base64.b64decode('H4sIAAAAAAAC/9WWzXIbRwyEXyXFc0qaHwxmkHvOeQQWZgaImRJJhaRSkV1+9/QqluOVEll2fEgOUlFL7c63ALob7zaUNz98925z0L3hw+Zi+9vjSW+243jw3Wmvl93xsD2bTcrbk50vx5Ndvd3dbr7/btPvL3bGTVIk1CK4cn6jqfDynChOs0QuFGmYSyKpnVuMRDqbZqJcLXbNHnP1Jj33VrR7CXl6ARSe5rubh+e/20zTebM72PYj3tSLXv+JdX056e6R8epw+/bhlke40ohaSyu4qu5BRwk02JsVHW1KjYEApj1Lq61ZGkSFKHDNMXRKPrWAN9gYm/d43MtMv+nNbj4U7xlRSjFwWAFRTzVqneKceqAsQcijRp8NpfFcZ1AUMWvNJRTyWTVRz9HjSIYXfAXQ8nm718PO0cSrX87HwwpKIq8bWMFERS22YJ1CsVpKbi5oVygxUUxztDyrsLhMVuUknM1GnpKM+SmSjjd2emjSarQe8c53+72e7p+D4awU8xotWwpWsucwcqAwYxqSwxxZ8c+1ZOvV2a3z0ECzDy2Gnkpyo84612g3erHDuP8KNMohpbJC0zC4Rx9VTEIa+LqhgzNbk5JcQ2ILMXgmx1tp6EKMW8NEzdDKEddo54v+DKhf73Z40lcAxiS1xhWgt1lZxxzRKJVYjebSZadcppH3wVPR9GihF0hDUscREfLWEjpHWwGWELZ2uJyOt/cLGD7cfJYpRQl5PWpWLctwGUOiiJgSV6DEhrKRqGH6A1SgPemo3JQJwshzjiRkKecHpvPQG9TnvHtr2/3u98vdyR5Z8Gcq16e7w/nDle0B5OH6px8/zuUddHE87UO87os8bi8r5swM36pPDG5xA4pWOAKHxlCaUkbmaQ6wgY62UiKpjc4eexiTm7D76MbB/0GyH9D/cly3E8bTzs8rmYNIWHdXW4IeoEiPMdZhDCHUWDLngcsd3+Q4JnRd4XvD4WlNMayW4YipSnmAGsdpS7W2z+k+nb6r2/v1sMX8JAM0qdSZmEcIEWKNE8o1C7M0NLczp0Ipozx9iQgIV+HCUMaMbLkM2bxfcD6WYPuN3xO2+crko5eSLz/pwRDFdBo8vnHhBBE1TR5ScVU40+RJJkYweO1KmSE9TVNCGMU4F3998tGnyUd/l3ylpLV1ogopZOQIxhHqzm05PgrPnDrCxah5ZM+KqcXsZtUKJ2sY4MJaRy+fDRr6ryUffXHytQDp9lHVgjbGPHJF/Buk7gLzCXMxzlBhABB0lSZesd/AQrvD3VP8ouSjF5Mv8rp9spxoLQT0FgtW0gjDwdnLCHlHLmPJIi+OiacJe6gep5PX1KCuLuOLku8FNEoicd3IDpHPEjDvrFxg4lrwe0wMOn40Rk3DZq51QqRw7mJ4E41YubD0SSpfkXz0YvJxTE9qNyvECvOZix+xKCOKmgfGrkAdeS0DV7CfAhItX4Z1wsUDVotQlF6XfPRS8rWW10VrzDjZuGrGXiLYYHwEmAQWgxw6Son8puJ5CEKapQ1poXfu1nUibuzl5KNnyUffIvlydm5h1D6nLkPXm/tMNfFkVuzSMLHUUUgZpdQ4JdYWu5siuRM2i/6a5KPPJR8/2QkRv33xUUbXsGTVWrH7JC65Y8dCC6EJwqvL7Fxbl66IH4fB+IjLvlP/L8n379/z/R8wt59B9A0AAA==')))
for seed,item in receipts.items():
 archive=Path('/content')/item['name'];assert archive.stat().st_size==item['bytes'] and hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()==item['sha256']
 with zipfile.ZipFile(archive) as z:
  assert set(z.namelist())==set(item['files'])
  for name,meta in item['files'].items():
   assert not Path(name).is_absolute() and '..' not in Path(name).parts
   data=z.read(name);assert len(data)==meta['bytes'] and hashlib.sha256(data).hexdigest()==meta['sha256']
   target=root/name
   if target.exists():assert target.read_bytes()==data,name
   else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
 refs=root/f'deadline_temporal_mixture_seed{seed}_references.json';assert hashlib.file_digest(refs.open('rb'),'sha256').hexdigest()==item['reference_sha256']
 refs=json.loads(refs.read_text());missing=[name for name in refs['files'] if not (root/name).exists()];assert not missing,missing
 for name,expected in refs['files'].items():assert hashlib.file_digest((root/name).open('rb'),'sha256').hexdigest()==expected,name
 print('TEMPORAL_CONFIRM_PREFLIGHT',seed,len(refs['files']),'files verified')
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
print('TEMPORAL_CONFIRM_READY',torch.cuda.get_device_name(0))
