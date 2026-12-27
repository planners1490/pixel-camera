import numpy as np,ctypes as ct
from pathlib import Path
root=Path('.lab')
V,I,F=ct.c_void_p,ct.c_int,ct.c_float
class Model:
    _libraries={}
    def __init__(self,name):
        self.d=ct.CDLL(str(root/'bin'/(name+'.dylib')))
        # dyld can reuse an install name even for two differently named
        # files. Reject aliases so a comparison never silently reuses a build.
        assert self._libraries.setdefault(self.d._handle,name)==name,(name,self._libraries)
        self.d.layer.argtypes=[I,V,I,V]
        self.d.lutNir.argtypes=[V,I,V]
        self.d.autoEV.argtypes=[V,I,I,I]
        self.d.autoEV.restype=F
        self.d.render.argtypes=[I,V,I,I,V,V,I,I,V]
        for f in (self.d.layer,self.d.lutNir,self.d.render):f.restype=None
    def layer(self,k,v):
        a=np.ascontiguousarray(v,'f')
        y=np.empty_like(a)
        self.d.layer(k,a.ctypes.data,a.size//3,y.ctypes.data)
        return y
    def nir(self,v):
        a=np.ascontiguousarray(v,'f')
        y=np.empty(a.shape[:-1],'f')
        self.d.lutNir(a.ctypes.data,y.size,y.ctypes.data)
        return y
    def gain(self,k,v):
        a=np.ascontiguousarray(v,'f')
        return self.d.autoEV(a.ctypes.data,a.shape[1],a.shape[0],k)
    def render(self,k,v,ev100=12,ev=0,grain=1,halation=1,seed=42,sd=.0004,nir=None,nir_exposure=1.,uv=(0.,0.),flicker=False):
        a=np.ascontiguousarray(v,'f')
        y=np.empty_like(a)
        opts=np.array([ev100,ev,grain,halation,seed,sd,nir_exposure,*uv,flicker],'f')
        if nir is not None:nir=np.ascontiguousarray(nir,'f')
        self.d.render(k,a.ctypes.data,a.shape[1],a.shape[0],opts.ctypes.data,*((nir.ctypes.data,nir.shape[1],nir.shape[0]) if nir is not None else (None,0,0)),y.ctypes.data)
        assert np.isfinite(y).all()
        return y
    def infer(self,v,net):
        a=np.ascontiguousarray(v,'f')
        m=np.ascontiguousarray(net,'f')
        y=np.empty(a.shape[:-1],'f')
        assert y.shape==m.shape
        self.d.infer.argtypes=[V,I,I,V,V]
        self.d.infer.restype=None
        self.d.infer(a.ctypes.data,a.shape[1],a.shape[0],m.ctypes.data,y.ctypes.data)
        return y

    def gold_print(self,amounts):
        a=np.ascontiguousarray(amounts,'f')
        y=np.empty_like(a)
        self.d.printGold.argtypes=[V,I,V]
        self.d.printGold.restype=None
        self.d.printGold(a.ctypes.data,a.size//3,y.ctypes.data)
        return y

    def reference(self,k):
        self.d.referenceScale.argtypes=[I]
        self.d.referenceScale.restype=F
        return self.d.referenceScale(k)

    def condition(self,k,v,scene_ev,uv=(0.,0.),flicker=False):
        a=np.ascontiguousarray(v,'f')
        y=np.empty_like(a)
        opts=np.array([scene_ev,*uv,flicker],'f')
        state=np.zeros(3,'f')
        fn=self.d.condition
        fn.argtypes=[I,V,I,V,V,V]
        fn.restype=None
        fn(k,a.ctypes.data,a.size//3,y.ctypes.data,opts.ctypes.data,state.ctypes.data)
        assert np.isfinite(y).all() and np.isfinite(state).all()
        return y,state
    def cs41_print(self,stops):
        a=np.ascontiguousarray(stops,'f')
        y=np.empty_like(a)
        self.d.printTungsten.argtypes=[V,I,V]
        self.d.printTungsten.restype=None
        self.d.printTungsten(a.ctypes.data,a.size//3,y.ctypes.data)
        return y
