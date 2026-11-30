"""Conservative mathematical port of the authenticated harmonic PDE/basis.

Source: harmonic_collapsed_laml_recovery/collapsed_laml_study/reference.
Equations retained; no archived optimizer or experiment driver imported.
"""
import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from scipy.linalg import eigh, null_space
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.linalg import splu
CAP = 2.0
COEFCAP = 12.0
RADIUS = 1.5
RINGS = 20
RANK = 11

def radial(r):
    return r*r*np.log(np.maximum(r,1e-300))/(8*np.pi)

class BasePDE:
    def __init__(self,s,step=.075,k=K):
        self.s=s;self.step=step;self.p,self.dt,self.tri,self.ni,self.G,self.area=mesh(step);self.cent=self.p[self.tri].mean(axis=1)
        n=len(self.p);t=self.tri
        self.ii=np.repeat(t,3,axis=1).ravel();self.jj=np.tile(t,(1,3)).ravel()
        ix=self.dt.find_simplex(s);assert np.all(ix>=0);tf=self.dt.transform[ix];w=np.einsum('nij,nj->ni',tf[:,:2],s-tf[:,2]);w=np.c_[w,1-w.sum(axis=1)];self.P=csr_matrix((w.ravel(),(np.repeat(np.arange(len(s)),3),self.tri[ix].ravel())),shape=(len(s),n))
        # Same Wood-style radial TPS construction as earlier pilots, including
        # proper shrinkage of the two linear conductivity modes; omit constants.
        # Reference square independent of the paint and mesh size.
        self.bs=Basis(grid(25)*1.4,k);self.q=k-1
        def design(x): return np.c_[np.sqrt(12)*x/1.4,self.bs.eval(x)*np.sqrt(self.bs.pen.min()/self.bs.pen)]
        ref=design(grid(25));self.norm=np.sqrt(np.mean(np.sum(ref**2,axis=1)));self.B=design(self.cent)/self.norm
        self.obs_tri=ix
    def tensors(self,b,deriv=False):
        # Smooth bounded raw coefficient map, then smooth pointwise cap of log H eigenvalues.
        beta=b.reshape(2,self.q);c=np.sqrt(1+np.sum(beta*beta)/COEFCAP**2);raw=self.B@(beta/c).T
        t=np.sqrt(1+np.sum(raw*raw,axis=1)/CAP**2);g=raw/t[:,None];r=np.linalg.norm(g,axis=1);sh=np.ones_like(r);dh=np.full_like(r,1/3.)
        ok=r>1e-4;sh[ok]=np.sinh(r[ok])/r[ok];dh[ok]=(r[ok]*np.cosh(r[ok])-np.sinh(r[ok]))/r[ok]**3
        sh[~ok]=1+r[~ok]**2/6;dh[~ok]=1/3+r[~ok]**2/30
        M=np.zeros((len(r),2,2));M[:,0,0]=g[:,0];M[:,1,1]=-g[:,0];M[:,0,1]=M[:,1,0]=g[:,1]
        H=np.cosh(r)[:,None,None]*np.eye(2)+sh[:,None,None]*M
        if deriv:return H,(beta,c,raw,t,g,sh,dh,M)
        return H
    def solveH(self,H,boundary=None):
        G=self.G;el=self.area[:,None,None]*np.einsum('tai,tij,tbj->tab',G,H,G,optimize=True);N=len(self.p);Kmat=coo_matrix((el.ravel(),(self.ii,self.jj)),shape=(N,N)).tocsc();Kmat.sum_duplicates();I=self.ni;lu=splu(Kmat[:I,:I].tocsc());W=self.p.copy() if boundary is None else boundary.copy();W[:I]=lu.solve(-(Kmat[:I,I:]@W[I:]));return W,lu,Kmat
    def map(self,b):return self.solveH(self.tensors(b))[0]
    def pullback(self,W,lu,dW,aux):
        beta,c,raw,t,g,sh,dh,M=aux;L=np.zeros_like(W);L[:self.ni]=lu.solve(dW[:self.ni]);GW=np.einsum('tai,taj->tij',self.G,W[self.tri]);GL=np.einsum('tai,taj->tij',self.G,L[self.tri]);D=-self.area[:,None,None]*np.einsum('tik,tjk->tij',GL,GW)
        # dH/dg_j = sh*g_j I + dh*g_j M + sh*dM/dg_j
        v=sh*np.trace(D,axis1=1,axis2=2)+dh*np.sum(D*M,axis=(1,2));dg=v[:,None]*g+sh[:,None]*np.c_[D[:,0,0]-D[:,1,1],D[:,0,1]+D[:,1,0]]
        dr=dg/t[:,None]-raw*np.sum(dg*raw,axis=1)[:,None]/(CAP**2*t[:,None]**3);db=(self.B.T@dr).T
        return (db/c-beta*np.sum(beta*db)/(COEFCAP**2*c**3)).ravel()
    def jac(self,W):return np.einsum('taj,tai->tji',W[self.tri],self.G)
    def geom(self,W):
        J=self.jac(W);sv=np.linalg.svd(J,compute_uv=False);mask=np.max(np.abs(self.cent),axis=1)<=.5
        return dict(min_det=float(np.linalg.det(J).min()),flips=int(np.sum(np.linalg.det(J)<=0)),min_sv=float(sv[:,1].min()),max_sv=float(sv[:,0].max()),tissue_min_sv=float(sv[mask,1].min()),tissue_max_sv=float(sv[mask,0].max()),tissue_p01_sv=float(np.quantile(sv[mask,1],.01)),tissue_p99_sv=float(np.quantile(sv[mask,0],.99)))
    def nonstat(self,W,ell=3.):
        s=self.s;z=self.P@W;scale=(int(np.sqrt(len(s)))-1)/ell;C=cov(z*scale);J=self.jac(W)[self.obs_tri];D=s[None,:,:]-s[:,None,:];D=np.einsum('nij,nkj->nki',J,D);Ca=(1-NUG)*np.exp(-.5*scale**2*np.sum(D*D,axis=2));Ca.flat[::len(s)+1]+=NUG
        A=np.linalg.lstsq(np.c_[np.ones(len(s)),s],z,rcond=None)[0];Caff=cov(np.c_[np.ones(len(s)),s]@A*scale)
        return dict(nonaffine_cov=float(np.linalg.norm(C-Caff)/np.linalg.norm(C)),local_linear_cov=float(np.linalg.norm(C-Ca)/np.linalg.norm(C)))


def hexpoints(R,N):
    ij=np.array([(i,j) for i in range(-N,N+1) for j in range(-N,N+1) if max(abs(i),abs(j),abs(i+j))<=N]);p=R/N*np.c_[ij[:,0]+ij[:,1]/2,np.sqrt(3)/2*ij[:,1]];inside=np.max(np.abs(np.c_[ij,ij.sum(axis=1)]),axis=1)<N;return p,inside

def hexmesh(R,N):
    p,intr=hexpoints(R,N);p=np.r_[p[intr],p[~intr]];dt=Delaunay(p);tri=dt.simplices.copy();v=p[tri];J=np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0]],axis=-1);det=np.linalg.det(J);assert np.all(det>0);G=np.einsum('ij,tjk->tik',np.array([[-1.,-1.],[1.,0.],[0.,1.]]),np.linalg.inv(J));area=det/2
    assert np.max(abs(np.linalg.norm(v-np.roll(v,1,axis=1),axis=2)-R/N))<1e-10
    return p,dt,tri,int(intr.sum()),G,area

class PaddedBasis:
    def __init__(self,R,k=RANK):
        self.kn=hexpoints(R,7)[0];ref=hexpoints(R,15)[0];T=np.c_[np.ones(len(self.kn)),self.kn];E=radial(cdist(self.kn,self.kn));e,U=eigh(E);ii=np.argsort(abs(e))[::-1][:k];e=e[ii];U=U[:,ii];Z=null_space(T.T@U);A=U@Z;X=radial(cdist(ref,self.kn))@A;P=np.c_[np.ones(len(ref)),ref];aff=np.linalg.lstsq(P,X,rcond=None)[0];X-=P@aff;Q,RR=np.linalg.qr(X/np.sqrt(len(ref)));Ri=np.linalg.inv(RR);d,V=eigh(Ri.T@(Z.T@(e[:,None]*Z))@Ri);assert d.min()>0;self.A=A@Ri@V*np.sqrt(d.min()/d);self.aff=aff@Ri@V*np.sqrt(d.min()/d);self.lin=1/np.sqrt(np.mean(ref[:,0]**2));self.norm=np.sqrt(np.mean(np.sum(self.design0(ref)**2,axis=1)));self.q=k-1
    def design0(self,x):return np.c_[x*self.lin,radial(cdist(x,self.kn))@self.A-np.c_[np.ones(len(x)),x]@self.aff]
    def design(self,x):return self.design0(x)/self.norm

class PDE(BasePDE):
    def __init__(self,s,R=RADIUS,N=RINGS,k=RANK,bs=None):
        self.s=s;self.R=R;self.N=N;self.p,self.dt,self.tri,self.ni,self.G,self.area=hexmesh(R,N);self.cent=self.p[self.tri].mean(axis=1);t=self.tri;n=len(self.p);self.ii=np.repeat(t,3,axis=1).ravel();self.jj=np.tile(t,(1,3)).ravel();ix=self.dt.find_simplex(s);assert np.all(ix>=0);tf=self.dt.transform[ix];w=np.einsum('nij,nj->ni',tf[:,:2],s-tf[:,2]);w=np.c_[w,1-w.sum(axis=1)];self.P=csr_matrix((w.ravel(),(np.repeat(np.arange(len(s)),3),t[ix].ravel())),shape=(len(s),n));self.obs_tri=ix;self.bs=bs or PaddedBasis(R,k);self.q=self.bs.q;self.B=self.bs.design(self.cent)

