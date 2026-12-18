import numpy as np
import pytest
from src.variable_diffusion import build_variable_diffusion
from scipy.sparse.linalg import cg

def test_symmetry_positive():
    A=build_variable_diffusion(5).matrix.toarray()
    assert np.allclose(A,A.T)
    assert np.linalg.eigvalsh(A).min()>0

def test_constant_limit():
    from src.problems import build_poisson_2d
    A=build_variable_diffusion(5,0).matrix
    assert np.allclose(A.toarray(),build_poisson_2d(5).matrix.toarray())

def test_order():
    errors=[]
    for n in (15,31,63):
        s=build_variable_diffusion(n)
        x,info=cg(s.matrix,s.rhs,rtol=1e-11)
        assert info==0
        errors.append(np.linalg.norm(x-s.u_exact)/np.linalg.norm(s.u_exact))
    assert all(3.5 < a/b < 4.5 for a,b in zip(errors,errors[1:]))

def test_invalid():
    with pytest.raises(ValueError):
        build_variable_diffusion(4,-1)
