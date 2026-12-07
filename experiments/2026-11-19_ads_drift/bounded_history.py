"""Fixed-size daily server history. Retains decayed class counts, without recording flow rows."""
import numpy as np
def hashed(x,seed):
    with np.errstate(over='ignore'):
        x=np.asarray(x,'u8')+np.uint64(seed)
        x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        return x^(x>>np.uint64(31))
class History:
    def __init__(self,width,half_life):
        if width<4 or width&(width-1) or half_life<=0:raise ValueError('Expected a positive half-life and power-of-two width of at least four')
        self.width=width;self.half_life=half_life;self.day=None
        self.world=np.zeros(53,'f4');self.host=np.zeros((2,width,53),'f4');self.group=np.zeros((2,width//4,53),'f4')
    @property
    def numeric_bytes(self):return self.host.nbytes+self.group.nbytes+self.world.nbytes
    def buckets(self,key,w):return [(hashed(key,s)&np.uint64(w-1)).astype('i4') for s in (10539827,941930513)]
    def advance(self,day,completed):
        if self.day is not None and day!=self.day+1:raise ValueError('Advance in consecutive UTC calendar days')
        # completed contains exactly the flows whose conservative ending time fell in the previous UTC day.
        end=np.asarray(completed['end']);last=np.ceil(end+3600)
        if ((last<(day-1)*86400)|(last>=day*86400)).any():raise ValueError('Supplied historical event outside the completed day')
        self.day=int(day);decay=2**(-1/self.half_life);label=np.asarray(completed['pred'],'i4')
        if np.any((label<0)|(label>=53)):raise ValueError('Invalid historical service code')
        self.world*=decay;self.world+=np.bincount(label,minlength=53).astype('f4')
        for table,k in [(self.group,'group'),(self.host,'host')]:
            table*=decay
            for r,ix in enumerate(self.buckets(completed[k],table.shape[1])):
                np.add.at(table[r],(ix,label),1.)
    def offsets(self,now,prior,alpha):
        ts=np.asarray(now['start']);top=np.asarray(now['top'],'i8')
        if self.day is None or (np.floor(ts/86400)!=self.day).any():raise ValueError('Query must fall inside the active UTC day')
        prior=np.asarray(prior,'f4')[top]
        gp=(self.world[top]+100*prior)/(self.world.sum()+100)
        prev=gp
        for tab,k in [(self.group,'group'),(self.host,'host')]:
            left,right=self.buckets(now[k],tab.shape[1]);total=tab.sum(2)
            j=(total[1,right]<total[0,left]).astype('i4');ix=np.where(j==1,right,left)
            seen=tab[j[:,None],ix[:,None],top];prev=(seen+alpha*prev)/(total[j,ix,None]+alpha)
        delta=.25*np.log(np.maximum(1.e-9,gp)/prior).clip(-5,5)+np.log(np.maximum(1.e-9,prev)/np.maximum(1.e-9,gp)).clip(-5,5)
        return delta
class PackedHistory(History):
    def __init__(self,width,half_life,precision):
        if precision not in ('f16','u8'):raise ValueError('Unknown counter format')
        super().__init__(width,half_life);self.precision=precision
        dtype='f2' if precision=='f16' else 'u1';self.host=self.host.astype(dtype);self.group=self.group.astype(dtype)
        self.scales={k:np.ones(a.shape[:2],'f4') for k,a in [('host',self.host),('group',self.group)]}
    @property
    def numeric_bytes(self):return super().numeric_bytes+sum(a.nbytes for a in self.scales.values())
    def advance(self,day,completed):
        if self.day is not None and day!=self.day+1:raise ValueError('Advance in consecutive UTC calendar days')
        last=np.ceil(np.asarray(completed['end'])+3600)
        if ((last<(day-1)*86400)|(last>=day*86400)).any():raise ValueError('Event outside completed UTC day')
        self.day=int(day);decay=2**(-1/self.half_life);y=np.asarray(completed['pred'],'i4')
        if np.any((y<0)|(y>=53)):raise ValueError('Invalid historical service code')
        self.world*=decay;self.world+=np.bincount(y,minlength=53)
        for k in ('host','group'):
            table=getattr(self,k);scales=self.scales[k];width=table.shape[1]
            for r,ix in enumerate(self.buckets(completed[k],width)):
                value=table[r].astype('f4')*(decay*scales[r,:,None])
                value+=np.bincount(ix*53+y,minlength=width*53).reshape(width,53)
                if self.precision=='u8':
                    sc=np.maximum(value.max(1)/255,1.e-7)
                    table[r]=np.rint(value/sc[:,None]).clip(0,255).astype('u1')
                else:
                    sc=np.maximum(value.max(1)/60000,1.)
                    table[r]=(value/sc[:,None]).astype('f2')
                scales[r]=sc
    def offsets(self,now,prior,alpha):
        ts=np.asarray(now['start']);top=np.asarray(now['top'],'i8')
        if self.day is None or (np.floor(ts/86400)!=self.day).any():raise ValueError('Query must fall inside active UTC day')
        prior=np.asarray(prior,'f4')[top];gp=(self.world[top]+100*prior)/(self.world.sum()+100);prev=gp
        for k in ('group','host'):
            table=getattr(self,k);sc=self.scales[k];left,right=self.buckets(now[k],table.shape[1])
            totals=table.sum(2,dtype='f4')*sc;j=(totals[1,right]<totals[0,left]).astype('i4');ix=np.where(j==1,right,left)
            hits=table[j[:,None],ix[:,None],top].astype('f4')*sc[j,ix,None];prev=(hits+alpha*prev)/(totals[j,ix,None]+alpha)
        return .25*np.log(np.maximum(1.e-9,gp)/prior).clip(-5,5)+np.log(np.maximum(1.e-9,prev)/np.maximum(1.e-9,gp)).clip(-5,5)
def replay(past,now,prior,width,half_life,alpha,precision='f32'):
    finish=np.floor(np.ceil(np.asarray(past['end'])+3600)/86400).astype('i8');qo=np.floor(np.asarray(now['start'])/86400).astype('i8')
    hist=np.argsort(finish,kind='stable');targets=np.argsort(qo,kind='stable');fd=finish[hist];qd=qo[targets];table=History(width,half_life) if precision=='f32' else PackedHistory(width,half_life,precision)
    result=np.empty(np.shape(now['top']),'f4')
    for day in range(int(min(qd.min(),fd.min())),int(qd.max())+1):
        a,b=np.searchsorted(fd,[day-1,day]);i=hist[a:b];table.advance(day,{k:past[k][i] for k in ('pred','end','host','group')})
        a,b=np.searchsorted(qd,[day,day+1]);ix=targets[a:b]
        if len(ix):result[ix]=table.offsets({k:now[k][ix] for k in ('top','start','host','group')},prior,alpha)
    return result,table.numeric_bytes
