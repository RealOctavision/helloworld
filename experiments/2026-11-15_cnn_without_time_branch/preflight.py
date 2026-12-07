"""Focused structural, initialization, inference, and gradient checks; no test reads."""
import copy
from core import *


def main():
    setup(4)
    reference = ReferenceClassifier(815, 'no_ipt', 'mlp', 'public', 'train')
    compact = Classifier()
    old, new = reference.state_dict(), compact.state_dict()
    sliced = ['backbone.cnn_ppi.0.conv1.weight',
              'backbone.cnn_ppi.0.downsample.1.weight']
    for key, value in new.items():
        expected = old[key][:, 10:] if key in sliced else old[key]
        assert torch.equal(value, expected), key
    assert not any('ipt' in k for k in new)
    assert not any(isinstance(m, nn.Embedding) and m.embedding_dim == 10
                   for m in compact.modules())
    ix = np.load(DATA/'calibration_probe.npy')[:2048]
    source = np.load(DATA/'X.npy', mmap_mode='r')
    xx = np.array(source[ix], dtype='f4')
    result = {'old_parameters': sum(p.numel() for p in reference.parameters()),
              'new_parameters': sum(p.numel() for p in compact.parameters()),
              'shared_initial_weights_exactly_equal': True,
              'no_timing_parameters_or_buffers': True, 'devices': {}}
    for dev in ['cpu', 'mps']:
        if dev == 'mps' and not torch.backends.mps.is_available():
            continue
        a = copy.deepcopy(reference).to(dev).eval()
        b = copy.deepcopy(compact).to(dev).eval()
        x = torch.as_tensor(xx, device=dev)
        with torch.inference_mode():
            za, zb = a(x), b(x[:, 1:])
            error = float((za-zb).abs().max().cpu())
            agree = float((za.argmax(1)==zb.argmax(1)).float().mean().cpu())
        assert error < 2e-4 and agree == 1.0, (dev,error,agree)
        # Same dropout draws and retained-gradient comparison on one real batch.
        a.train();b.train();labels=torch.arange(128,device=dev)%53
        torch.manual_seed(991);la=F.cross_entropy(a(x[:128]),labels);la.backward()
        torch.manual_seed(991);lb=F.cross_entropy(b(x[:128,1:]),labels);lb.backward()
        assert abs(float((la-lb).detach().cpu())) < 2e-4
        grads = dict(a.named_parameters()); max_grad = 0.
        for key,value in b.named_parameters():
            if value.grad is None:continue
            original=grads[key].grad
            if key in sliced:original=original[:,10:]
            max_grad=max(max_grad,float((value.grad-original).abs().max().cpu()))
        assert max_grad < 2e-3, (dev,max_grad)
        result['devices'][dev]={'max_logit_difference':error,'prediction_agreement':agree,
                                'max_retained_gradient_difference':max_grad}
        del a,b,x,za,zb,la,lb
        if dev=='mps':torch.mps.empty_cache()
    dump(HERE/'preflight.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
