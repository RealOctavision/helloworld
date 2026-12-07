"""Run the authors' UCDAVIS19 fine-tuning code for both packet summaries.

Pass the pinned tc-transfer checkout and the extracted tcbench v3 parquet directory.
The comparison adds three region summaries to the original average pooling. The
five distinct stratified splits are run twice as in the authors' released result JSON.
"""
import argparse
import functools
import subprocess
import tempfile
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from ucd_paper import HERE, Weights, core, load_rows

class RegionMeans(nn.Module):
    def forward(self,x):
        return torch.cat((x.mean(dim=2),F.adaptive_avg_pool1d(x,3).flatten(1)),dim=1)

def main(repo,parquet):
    revision=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    assert revision=="5a8aa0fc022668a991148ce0576354eaa2a775f7"
    sys.path.insert(0,str(repo))
    from experiment_wrapper.structured_config import Config,DatasetConfig,EmbedderFinetuning,EmbedderFeatures
    from tc_transfer import model_utils
    from tc_transfer.finetune_utils import finetune,heads
    core.setup(4)
    device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weightdir=HERE.parents[1]/"research/2026-09-22_plan_support/models"
    assert core.sha(weightdir/Weights.DEFAULT.value.file_name)==core.sha(core.PUBLIC)
    model_utils.model_30pktTCNET_256=functools.partial(model_utils.model_30pktTCNET_256,model_dir=str(weightdir))
    original_loader=model_utils.load_30pktTCNET_256
    pretrain,labels,ids=load_rows(parquet/"ucdavis-icdm19.parquet","pretraining")
    tests={k:load_rows(parquet/"imc23"/f"test_split_{k}.parquet",None) for k in ("human","script")}
    assert (len(pretrain),len(tests["human"][0]),len(tests["script"][0]))==(6439,83,150)
    encoder=LabelEncoder().fit(labels)
    folder=HERE/"ucd_ft";folder.mkdir(exist_ok=True)
    for seed in range(10):
        split=seed//2
        tr,va=train_test_split(np.arange(len(labels)),test_size=.2,random_state=42+split,stratify=labels)
        for kind in ("author_avg","avg_three_regions"):
            name=f"{kind}_{seed}"
            if (folder/(name+".json")).exists():continue
            def load(config,device,silent=True):
                m,trf=original_loader(config,device,silent=True)
                if kind=="avg_three_regions":m.backbone_model.cnn_ppi_global_pool=nn.Sequential(RegionMeans()).to(device)
                return m,trf
            finetune.load_30pktTCNET_256=load
            torch.manual_seed(24600+seed);np.random.seed(24600+seed)
            with tempfile.TemporaryDirectory() as tmp:
                c=Config(dataset=DatasetConfig(name="UCDAVIS19-Human"),temp_dir=tmp)
                c.embedder_finetuning=EmbedderFinetuning.LAYERWISE_LR
                c.embedder_features=EmbedderFeatures.CNN_BACKBONE_PLUS_AVG_POOLING
                c.batch_size=64;c.num_epochs=10;c.warmup_epochs=2;c.lr=10**-2.75
                c.layerwise_lr_mult=.65;c.head_dropout=.25;c.feature_space_reg_alpha=100
                model,trf=load(c,device)
                def dataset(x,y):return model_utils.DatasetWithTransform(x.copy(),y,trf,encoder)
                train=dataset(pretrain[tr],labels[tr]);val=dataset(pretrain[va],labels[va])
                head=heads.build_classification_head(model,train,val,c,device,silent=True)
                torch.manual_seed(36900+seed)
                best=finetune.train_classification_head_and_finetune_embedding_model(train,val,model,head,c,device,silent=True)
                pred={}
                metrics={}
                model.eval();head.eval()
                with torch.inference_mode():
                    for key,(xx,yy,_) in tests.items():
                        e=model_utils.compute_embeddings(model,dataset(xx,yy),device)
                        pp=encoder.inverse_transform(head(e).argmax(1).cpu().numpy())
                        pred[key]=pp;metrics[key]=float(np.mean(pp==yy))
                np.savez_compressed(folder/(name+".npz"),**pred)
                row=dict(kind=kind,seed=seed,split=split,best_val_accuracy=best,test=metrics,source=revision)
                core.dump(folder/(name+".json"),row)
                print(name,round(float(best),4),metrics,flush=True)
if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("repo",type=Path);arg.add_argument("parquet",type=Path);a=arg.parse_args();main(a.repo,a.parquet)
