"""Teacher-forced token probabilities. Only diagnostics use floats."""
from math import log2
from reference.match import Matcher
from reference.fixed import TOTAL
from reference.coder import _interval, _offset, END

class Counts:
    """Sparse continuation histogram with a prefix tree for wide contexts."""
    __slots__ = 'bins','tree','total'
    def __init__(self, initial):
        self.bins = {initial:1}
        self.total = 1
        self.tree = None

    def prefix(self, token):
        if self.tree is None:
            return sum(count for k,count in self.bins.items() if k<token)
        s=0
        while token:
            s+=self.tree.get(token,0)
            token-=token&-token
        return s

    def bump(self, token, count):
        j=token+1
        while j<=65536:
            self.tree[j]=self.tree.get(j,0)+count
            j+=j&-j

    def add(self, token):
        self.bins[token]=self.bins.get(token,0)+1
        self.total+=1
        if self.tree is not None:
            self.bump(token,1)
        elif len(self.bins)>=48:
            self.tree={}
            for k,v in self.bins.items():
                self.bump(k,v)

class Ngrams:
    def __init__(self):
        self.tables=[{} for _ in range(6)]
        self.history=()

    def predict_then_update(self, token):
        rows=[]
        for i,table in enumerate(self.tables):
            if i>len(self.history):
                break
            key=self.history[-i:] if i else ()
            hist=table.get(key)
            if hist is None:
                table[key]=token
            elif isinstance(hist,int):
                rows.append((i,int(hist<token),int(hist==token),1))
                table[key]=Counts(hist)
                table[key].add(token)
            else:
                rows.append((i,hist.prefix(token),hist.bins.get(token,0),hist.total))
                hist.add(token)
        self.history=(*self.history[-4:],token)
        return rows

class Mixer:
    # The neural CDF is updated from shortest to longest matching context.
    # Each order has a separate posterior estimate for each support bucket.
    def __init__(self, mass):
        self.state=[[32*(32<<i)]*5 for i in range(6)]
        self.mass=mass

    def apply(self, low, high, ideal, rows):
        for i,left,count,total in rows:
            slot=min(4,total.bit_length()-1)
            score=self.state[i][slot]
            weight=min(3968,max(2,(score+16)//32))
            a,b=left*self.mass//total,(left+count)*self.mass//total
            model=(4096-weight)*(high-low+1)
            gram=weight*(b-a)
            posterior=(gram*4096)//(model+gram)
            self.state[i][slot]=max(0,score+posterior-weight)
            low=((4096-weight)*low+weight*a)//4096
            high=((4096-weight)*high+weight*b)//4096
            # Same integer weights, before quantizing the distribution.
            ideal=((4096-weight)*ideal+weight*count/total)/4096
        return low,high,ideal

def current(low,high,ideal,guess,weight,token,mass):
    if not weight:
        return low,high,ideal
    extra=mass-((256-weight)*mass>>8)
    a=((256-weight)*low>>8)+extra*(guess<token)
    b=((256-weight)*high>>8)+extra*(guess<=token)
    return a,b,((256-weight)*ideal+weight*(guess==token))/256

def measure(data):
    vocab=int(data['vocab'])
    mass=TOTAL-vocab
    obs=data['obs']
    raw=data['ideal']
    biased=data['adjusted'] if 'adjusted' in data else []
    names=['base']+(['ngram','bias','combined'] if len(biased) else [])
    sums={name:[0.,0.,0] for name in names}
    offset=0
    for size in data['counts'].tolist():
        models={name:Mixer(mass) for name in names}
        hist=Ngrams()
        r1=Matcher() if data['mixed'] else None
        last=0
        states={name:(0,END,0) for name in names}
        for index in range(offset,offset+size):
            token,x,y,z,p,q,r=map(int,obs[index])
            base=x*mass//z,(x+y)*mass//z,2.**-float(raw[index])
            if len(biased):
                bias=p*mass//r,(p+q)*mass//r,2.**-float(biased[index])
                rows=hist.predict_then_update(token)
            if r1:
                guess,weight,_=r1.step(last)
                last=token
                base=current(*base,guess,weight,token,mass)
            for name in names:
                a,b,prob=bias if name in ('bias','combined') else base
                if name in ('ngram','combined'):
                    a,b,prob=models[name].apply(a,b,prob,rows)
                a+=token
                b+=token+1
                assert 0<=a<b<=TOTAL
                lo,hi,bits=states[name]
                lo,hi=_interval(lo,hi,a,b)
                while (sub:=_offset(lo,hi)) is not None:
                    lo,hi=2*(lo-sub),2*(hi-sub)+1
                    bits+=1
                states[name]=(lo,hi,bits)
                sums[name][0]-=log2(prob)
                sums[name][1]+=24-log2(b-a)
        offset+=size
        for name,(lo,hi,bits) in states.items():
            # Signed renormalization loss independent of byte padding. The
            # number of deferred E3 bits is already included in bits.
            sums[name][2]+=bits+32-log2(hi-lo+1)
    assert offset==len(obs)
    return {name:dict(ideal=ideal,cdf=cdf,coded=coded) for name,(ideal,cdf,coded) in sums.items()}
