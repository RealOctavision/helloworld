"""Matched CNN with a genuine two-channel DIR/SIZE input and no timing branch.

Reference code is the source snapshot of the existing no-IPT baseline run.
Only the dead timing embedding and its two first-block input projections change.
"""
from reference_core import *
from reference_core import Classifier as ReferenceClassifier
from cesnet_models.architectures.multimodal_cesnet_enhanced import ProcessIPT


class Classifier(ReferenceClassifier):
    def __init__(self, seed=815, arm='no_ipt', readout='mlp', initial='public',
                 bn_mode='train', time_mode='raw'):
        if arm != 'no_ipt' or readout != 'mlp' or time_mode != 'raw':
            raise ValueError('This controlled experiment supports only no-IPT MLP CNN.')
        super().__init__(seed, arm, readout, initial, bn_mode, time_mode)
        self.remove_time_branch()

    def remove_time_branch(self):
        b = self.backbone
        assert isinstance(b.cnn_ppi_stem, nn.Identity)
        assert b.pe_onehot_dirs and not b.pe_size_include_dir
        assert not b.use_mlp_flowstats and not b.use_mlp_shared
        width = b.packet_ipt_nn_embedding.embedding_dim
        assert width == 10 and b.packet_size_nn_embedding.embedding_dim == 20
        # With timing fixed to zero, bucket0 is a permanently zero padding row.
        assert torch.count_nonzero(b.packet_ipt_nn_embedding.weight[0]).item() == 0
        first = b.cnn_ppi[0]
        for layer in [first.conv1, first.downsample[1]]:
            assert type(layer).__name__ == 'PadConv1d' and layer.in_channels == 32
            assert layer.groups == 1
            # Assigning retained weights consumes no RNG, preserving head/dropout RNG.
            layer.weight = nn.Parameter(layer.weight.detach()[:, width:].clone())
            layer.in_channels -= width
        del b.packet_ipt_nn_embedding
        del b.ipt_bins
        b.pe_ipt_processing = ProcessIPT.NONE

    def features(self, x):
        if x.ndim != 3 or x.shape[1:] != (2, 30):
            raise ValueError('Expected [batch,2,30], ordered DIR,SIZE; no time channel.')
        direction, size = x[:, 0], x[:, 1]
        b = self.backbone
        embedded = torch.cat(((direction > 0).int().unsqueeze(-1),
                              (direction < 0).int().unsqueeze(-1),
                              b.packet_size_nn_embedding(size.int())), dim=2)
        return b.cnn_ppi_global_pool(b.cnn_ppi(embedded.transpose(1, 2)))


@torch.inference_mode()
def infer(model, x, indices, device, batch=1024, feature=False):
    model.eval()
    outputs = []
    for start in range(0, len(indices), batch):
        # Drop timing before allocating or transferring the model input tensor.
        a = np.array(x[indices[start:start + batch], 1:3, :], dtype='f4')
        tensor = torch.as_tensor(a, device=device)
        z = model.features(tensor) if feature else model(tensor)
        outputs.append(z.cpu().numpy())
    result = np.concatenate(outputs)
    assert np.isfinite(result).all()
    return result
