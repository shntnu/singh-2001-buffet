"""Algebraic C-grid for NACA 0012: square-root mapping, sheared, 320x64 cells (321x65 nodes)."""
import numpy as np, sys
from scipy.optimize import brentq
def make(name, ni=320, nj=64, iw=40, dy1=5e-6, te=0.003, mode="te", R=20.0, r1=1.2, nbl=36):
    na=(ni-2*iw)//2; xs=0.5*1.1019*0.12**2
    # surface points in xi=sqrt(x-xs) space, LE -> TE; density function per mode
    xiT=np.sqrt(1-xs); f=np.linspace(0,1,20001)
    x=(f*xiT)**2
    h=np.full_like(f,1.0)                              # relative spacing in xi
    ht=te/(2*xiT)                                      # wanted xi spacing at TE
    if mode in("te","shock"): h=np.minimum(1.0,(ht*na/xiT)+ (1-f)*2.2)   # refine to TE
    if mode=="shock": h=h*(1-0.6*np.exp(-((x-0.40)/0.13)**2))
    if mode=="tecoarse": h=1+1.0*np.exp(-((x-1.0)/0.25)**2)
    c=np.concatenate([[0],np.cumsum(.5*(1/h[1:]+1/h[:-1]))]); c/=c[-1]
    xi=np.interp(np.linspace(0,1,na+1),c,f)*xiT
    d0=xi[-1]-xi[-2]; L=np.sqrt(R)-xiT
    r=brentq(lambda q:d0*q*(q**iw-1)/(q-1)-L,1.0001,3)
    wake=xiT+np.cumsum(d0*r**np.arange(1,iw+1))
    up=np.concatenate([xi,wake]); XI=np.concatenate([-up[::-1],up[1:]])
    # surface in the mapped plane
    def ys(x): return .6*(.2969*np.sqrt(x)-.1260*x-.3516*x**2+.2843*x**3-.1036*x**4)
    xx=np.linspace(0,1,400001)**2; w=np.sqrt((xx-xs)+1j*ys(xx)); xw,ew=w.real,w.imag   # upper surface
    o=np.argsort(xw); A=np.abs(XI); es=np.where(A<xiT,np.interp(A,xw[o],ew[o]),0.0); es[np.abs(A-xiT)<1e-12]=0
    H=np.sqrt(R); X=np.zeros((nj+1,ni+1)); Y=X.copy()
    for i in range(ni+1):
        m=2*abs(XI[i]+1j*es[i]); d1=dy1/m
        if A[i]>xiT: d1*=1+30*(A[i]-xiT)               # wake spacing grows downstream
        T=H-es[i]
        def tot(r2):
            q=np.concatenate([np.full(nbl,r1),np.full(nj-1-nbl,r2)])
            # smooth ramp between the two ratios
            k=np.arange(nj-1); q=r1+(r2-r1)*.5*(1+np.tanh((k-nbl)/4.0)); return d1*np.concatenate([[1],np.cumprod(q)])
        r2=brentq(lambda z:tot(z).sum()-T,1.0,2.5); s=np.concatenate([[0],np.cumsum(tot(r2))]); s*=T/s[-1]
        z=(XI[i]+1j*(es[i]+s))**2+xs; X[:,i]=z.real; Y[:,i]=z.imag
    # force exact cut symmetry
    for i in range(iw+1): X[0,i]=X[0,ni-i]; Y[0,i]=Y[0,ni-i]=0.0
    X.astype(float).tofile(name+".x"); Y.astype(float).tofile(name+".y"); open(name+".dim","w").write(f"{ni} {nj} {iw}\n")
    u=X[0,ni//2:ni-iw+1]; dx=np.diff(u); g=lambda q:float(np.interp(q,.5*(u[1:]+u[:-1]),dx))
    print(f"{name:9s} dx at x=.3:{g(.3):.4f} .4:{g(.4):.4f} .5:{g(.5):.4f} .7:{g(.7):.4f} .9:{g(.9):.4f} TE:{dx[-1]:.4f} LE:{dx[0]:.5f} r_wake {r:.3f}")
if __name__=="__main__":
    make("g_te",mode="te"); make("g_uni",mode="uni"); make("g_shock",mode="shock"); make("g_tec",mode="tecoarse")
