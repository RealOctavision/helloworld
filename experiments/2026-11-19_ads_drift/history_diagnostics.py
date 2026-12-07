"""Report targeted errors, 53 classes and the previously fixed 500-review policy on the replay."""
from shared import *
from history_rows import D
from family_report import run as families
from locked_audit import run as audit
from comparisons import hist,sample
from remaining_errors import run as remaining
def run(part):
    name='history_guarded_teacher';directory=P/'cache'/part
    path=D/(part+'_teacher_chosen_pred.npy');link=directory/(name+'_pred.npy')
    if not link.exists():link.symlink_to(path)
    p=np.load(link,mmap_mode='r');local_evaluation().inspect(part,name,p)
    y=read(directory,'y');dt=read(folder('test'),'day') if part=='test' else read(directory,'day')
    days,ix=np.unique(dt,return_inverse=True);n=len(days);draw=np.random.default_rng(938514).multinomial(n,np.full(n,1/n),size=1600)
    vals=sample(hist(y.astype('i8'),p,ix,n),draw)
    dump(D/(part+'_absolute_confidence.json'),dict(days=n,absolute95=np.quantile(100*vals,[.025,.975],axis=0).T))
    remaining(part,name)
    if part=='test':families(part,name)
    audit(part,name)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1])
