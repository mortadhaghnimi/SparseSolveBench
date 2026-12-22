# Sparse matrices

BCSSTK14 is a structural-engineering matrix from the Harwell-Boeing collection.
The Matrix Market file used here was obtained from the NIST Matrix Market
archive:

https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc2/bcsstk14.mtx.gz

NIST Matrix Market: https://math.nist.gov/MatrixMarket/

The file is real and symmetric, with dimensions 1806 x 1806 and 32630 stored
nonzeros. After symmetric expansion, the CSR matrix has 63454 nonzeros.

Please cite the Matrix Market collection when redistributing or reporting
results from this matrix:

R. F. Boisvert, R. Pozo, K. Remington, R. Barrett, and J. J. Dongarra,
"Matrix Market: A Web Resource for Test Matrix Collections,"
in *Quality of Numerical Software: Assessment and Enhancement*,
Chapman & Hall, 1997.

To refresh the file:

```bash
mkdir -p data/matrices
curl -fL https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc2/bcsstk14.mtx.gz \
  -o data/matrices/bcsstk14.mtx.gz
gzip -dc data/matrices/bcsstk14.mtx.gz > data/matrices/bcsstk14.mtx
```
