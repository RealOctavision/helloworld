from pathlib import Path
import json,hashlib,base64,gzip,torch,importlib.metadata
root=Path('/content/quic_autoloop_20261001')
data=gzip.decompress(base64.b64decode('H4sIAAAAAAAC/42US4/bVgyF9/MrBl4H40ved7fTLLIpUDRFlwIvyYtRY1uuJAfJBPnvpaZ1unCSxis/aH085Dn8dHd/v1tWWi/L7qf73Xudxz6qDIeJ6TDM2nXWE+vu1VbXx4NuZZ/sw/Y3K7HSZXzW4Th+WC+z7hdVCbi3jxj360zjafjnq4fT+XkjuECxUYu+BhUCZa9QQ0691e4EcmGmVrITZMSUknQfa0OiiAGc9y+d/Aj8PR1GoXWcTld0aJiBstSesLngq6uhA0GXUmrrPosj7dVT9tHF0CUThuahA6OWEH4YbVgajnQauy7rw5/LdNrwUrNxU5Mk0UGnwqCq3qRjUW0cBEOKkWOT4BO3UEtGFpRcqWHTK14/nOkkKnvvzu/Wt4+/vH47YEzD4+vftre//v7mEXH4Q/VdSMPP09F2sDyc16eXHtgEba9S0FdijK2ww8IVsaaoaD8xQwSR2ElqhBqdq1VL6mQtXnsQJTmMJx36PD3raThf2mHkfdv0nteNlEwC2qOJMhdXKmXwAgV7ThVJo4FVmLsv1D352MtmgOghR8co6X9Iy+V4pPnjl+HmHGsvAIGDR0327N69tGaaWhQFzRW3WYfIiQHJd68JSnc+QtSUv48bztNkK7+hOkCXe2rZo42tBHWxxo7YQ43ZJR8QKnlldSWJmT4F9M48KNkB+1K/RV2V+EnnG16q3kqpN8gKySU1NEjiUCgKdwPYDHsA38xboaVUREuNhIpWQt9c31+X0dJ2gwMOEXuhYmHIPjefSuIEVKq3wwDSMmdXQmJPrvvuLNHNfEJBIAQstzv8V9dAQuf1JZu3Ehtgld48kw1LW3XOboGzcCBVsMja5lx1m4Uk51wCV81ijVDvbGflyuR5WpbhbPdskqs+np6mef1KMn2tthsQZ+coVO+YikQzp5iXLKncStWKBXw0C5mdzaGKgNaURbnh95hXyWA6jsv+qOs88vKfb53dOgtFa4JgK/WpGqZG33K3yESNGWuAiAQl2GigZUS7juAhmHPbF/Qkup8vp+HrBn44f9xo5k/c/G4xKbFzlNoSemyV1axjoyyl2UEomQIhFd/t9FIsrXMvGjTtDPb57vPd3+1Mfbs2BgAA'))
assert hashlib.sha256(data).hexdigest()=='1b103c2a5ac1a0c8b795e96c2fa42d7f955f33309fcbc17ce07935175651b794'
target=root/'deadline_frozen_native256_references.json'
if target.exists():assert target.read_bytes()==data
else:target.write_bytes(data)
refs=json.loads(data);missing=[]
for name,expected in refs['files'].items():
 p=root/name
 if not p.exists():missing.append(name)
 else:assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==expected,name
print('NATIVE256_PREFLIGHT',json.dumps(dict(gpu=torch.cuda.get_device_name(0),cesnet_models=importlib.metadata.version('cesnet-models'),files=len(refs['files']),missing=missing)),flush=True)
