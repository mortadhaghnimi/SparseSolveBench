"""Run a separate variable-coefficient diffusion experiment."""
import csv
import time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import cg, LinearOperator
from .variable_diffusion import build_variable_diffusion

def main():
    rows=[]
    for contrast in (0.,9.,99.):
        for n in (16,32,64,96):
            system=build_variable_diffusion(n,contrast)
            A,b=system.matrix,system.rhs
            for method in ('none','jacobi'):
                t=time.perf_counter()
                M=None if method=='none' else LinearOperator(A.shape,matvec=lambda x,d=1/A.diagonal():d*x,dtype=float)
                setup=time.perf_counter()-t
                count=[0]
                def callback(_): count[0]+=1
                x,info=cg(A,b,M=M,rtol=1e-10,atol=0,callback=callback)
                times=[]
                for _ in range(3):
                    t=time.perf_counter()
                    _,status=cg(A,b,M=M,rtol=1e-10,atol=0)
                    times.append(time.perf_counter()-t)
                    if status: raise RuntimeError(f'CG failed: {status}')
                residual=np.linalg.norm(b-A@x)/np.linalg.norm(b)
                error=np.linalg.norm(x-system.u_exact)/np.linalg.norm(system.u_exact)
                rows.append(dict(contrast=contrast,n=n,method=method,iterations=count[0],
                    info=info,true_residual=residual,pde_error=error,setup_s=setup,solve_median_s=float(np.median(times))))
    out=Path('results/variable_diffusion.csv')
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f'Wrote {len(rows)} rows to {out}')
if __name__=='__main__': main()
