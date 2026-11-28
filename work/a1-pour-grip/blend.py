"""Preserve the supported grasp until the short transition to independent vessel fall."""
from feature import inputs
from refit import *
from joints import exp,logrot
def generate(k):
    _,s,(m,d0,h,G,e,b,end,*_)=inputs(k);idx=np.arange(len(G))
    for v,t in [('clearuse1','patchclearuse11'),('cleardrop0','patchcleardrop01')]:
        srcd=out/('pour-'+v)/'final'/k;base=dict(np.load(srcd/'worker.npz'));other=np.load(out/('pour-'+t)/'final'/k/'worker.npz')['local']
        for i,(amp,lead) in enumerate([(.42,7),(.55,9),(.68,10),(.79,11),(.49,6),(.66,6)]):
            d=base.copy();l=d['local']=base['local'].copy();w=amp*smooth((idx-end+lead+4)/max(lead,3))
            for j,n in enumerate(h.names):
                if not n.startswith(s+'_'):continue
                a=l[:,j,:3,:3];a[:]=a@exp(logrot(a.transpose(0,2,1)@other[:,j,:3,:3])*w[:,None])
            dst=out/('pour-tail'+v+str(i))/'final'/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'source.json',read(srcd/'source.json'))
if __name__=='__main__':generate(sys.argv[2])
