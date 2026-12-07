"""Package frozen classifiers and the already approved validation subset only."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    source=json.loads((MAIN/'cnn_development/results.json').read_text())
    config=json.loads((MAIN/'cnn_bundle/protocol.json').read_text())
    bundle=HERE/'bundle';bundle.mkdir(exist_ok=False)
    for name in ['validation.npz','public_checkpoint.pth']:
        path=MAIN/'cnn_bundle'/name
        assert digest(path)==config['artifacts'][name]
        shutil.copyfile(path,bundle/name)
    assert digest(MAIN/'cnn_comparison.py')==config['runner_sha256']
    shutil.copyfile(MAIN/'cnn_comparison.py',bundle/'cnn_comparison.py')
    selected=[]
    for r in source['results']:
        name=f"{r['arm']}_s{r['seed']}"
        folder=MAIN/'cnn_development'/name
        assert digest(folder/'best.pt')==r['best_sha256']
        shutil.copyfile(folder/'best.pt',bundle/f'{name}.pt')
        shutil.copyfile(folder/'validation_predictions.npz',bundle/f'{name}_reference.npz')
        selected.append(dict(name=name,selected_epoch=r['selected_epoch'],sha256=r['best_sha256']))
    conditions=[dict(name='clean',group='clean',kind='clean')]
    for factor in [.25,.5,2,4]:
        conditions.append(dict(name=f'scale_{factor:g}',group=f'scale_{factor:g}',kind='scale',factor=factor))
    for sigma in [1,5,10]:
        for seed in [801,802,803]:
            conditions.append(dict(name=f'jitter_{sigma}ms_r{seed}',group=f'jitter_{sigma}ms',
                                   kind='jitter',sigma_ms=sigma,noise_seed=seed))
    protocol=dict(purpose='Frozen-model sensitivity to changes in stored first30 IPT',
        model_seeds=[701,702],arms=['no_ipt','with_ipt'],classes=config['classes'],conditions=conditions,
        noise_seeds=[801,802,803],selected_models=selected,validation_rows=4000,
        source_model_protocol_sha256=digest(MAIN/'cnn_bundle/protocol.json'),
        selection='All conditions fixed before inference; no refit, new checkpoint selection or calibration',
        perturbation='Change IPT only for valid packets after the first; SIZE/DIR and order unchanged',
        jitter='Independent N(0,sigma_ms^2) on stored gaps; common draws across sigma and all four models',
        quantization='Round to nearest integer ms with numpy.rint (ties to even), then clip [0,65000]',
        first_packet_and_padding='Remain exactly zero; padding mask is DIR!=0',
        limitation='Direct interval perturbation is not physical RTT/packet-delay emulation or external-network evaluation. Clipping negative noisy gaps introduces positive bias near zero.',
        test_scored=False,runner_sha256=digest(HERE/'run.py'),
        artifacts={p.name:digest(p) for p in sorted(bundle.iterdir())})
    (bundle/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    with zipfile.ZipFile(HERE/'colab_upload.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(HERE/'run.py','run.py')
        for p in sorted(bundle.iterdir()):z.write(p,'bundle/'+p.name)
    receipt=dict(sha256=digest(HERE/'colab_upload.zip'),bytes=(HERE/'colab_upload.zip').stat().st_size,
                 models=4,validation_rows=4000,conditions=len(conditions),model_evaluations=len(conditions)*4,
                 training_data_uploaded=False,test_data_uploaded=False)
    (HERE/'transfer.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
