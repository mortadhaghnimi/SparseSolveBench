"""Conservative face-flux discretization of -div(a grad u), a=1+c*x."""
import numpy as np
import scipy.sparse as sp
from .problems import LinearSystem, _interior_grid, manufactured_solution

def build_variable_diffusion(n: int, contrast: float = 9.0) -> LinearSystem:
    if not np.isfinite(contrast) or contrast < 0:
        raise ValueError("contrast must be finite and nonnegative")
    h, X, Y = _interior_grid(n)
    a = 1 + contrast * X
    east = 1 + contrast * (X + h/2)
    west = 1 + contrast * (X - h/2)
    # a depends only on x, so north/south face values equal the center.
    diag = (east + west + 2*a).ravel() / h**2
    A = sp.diags([diag], [0], shape=(n*n,n*n), format="csr")
    if n > 1:
        xoff = (-east[:, :-1] / h**2).ravel()
        yoff = (-a[:-1, :] / h**2).ravel()
        # Horizontal and vertical neighbors are connected by shared face coefficients.
        rows = np.arange(n*n).reshape(n,n)
        i,j = rows[:,:-1].ravel(), rows[:,1:].ravel()
        k,l = rows[:-1,:].ravel(), rows[1:,:].ravel()
        A += sp.coo_matrix((np.r_[xoff,xoff,yoff,yoff],
            (np.r_[i,j,k,l],np.r_[j,i,l,k])),shape=A.shape).tocsr()
    u, ux, _, uxx, uyy = manufactured_solution(X,Y)
    f = -a*(uxx+uyy) - contrast*ux
    return LinearSystem(f"variable_c{contrast:g}_n{n}","variable_diffusion",n,n*n,
        int(A.nnz),h,A,f.ravel(),u.ravel(),True,{"contrast":contrast})
