"""Run the original M2 training, then the frozen flow head and decision calibrations."""
from pathlib import Path
import importlib.metadata
import json
import zipfile
import torch

import original_train as packet
import flow_experiment as flow


def main():
    name = 'all53'
    p = flow.P
    out = flow.OUT
    work = Path(__file__).resolve().parent
    assert torch.cuda.is_bf16_supported() and flow.sha(work/'public.pth')==p['checkpoint_sha256']
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    env = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
               cesnet=importlib.metadata.version('cesnet-models'))
    (out/'environment.json').write_text(json.dumps(env))
    print(env,flush=True)
    data = flow.load_inputs()
    x,_,y,split,month = data
    if not (out/f'{name}.json').exists():
        packet.run(name,p['cohorts'][name],(x,y,split,month))
    p['base_models'][name] = flow.sha(out/f'{name}.pt')
    p['base_predictions'][name] = flow.sha(out/f'{name}_prediction.npy')
    (out/'base_reference.json').write_text(json.dumps(dict(model_sha256=p['base_models'][name],
                                                          predictions_sha256=p['base_predictions'][name])))
    flow.run_cohort(name,data,base_dir=out)
    path=work.parent/'all53_results.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.iterdir()):
            z.write(file,file.name)
    print('RESULT_SHA256',flow.sha(path),flush=True)


if __name__=='__main__':
    main()
