# Sparse matrices

This directory stores Matrix Market inputs for the C++/CUDA SpMV stack.
BCSSTK14 is committed. Additional benchmark matrices are described in
[manifest.json](manifest.json) and are downloaded on demand.

## BCSSTK14

BCSSTK14 is a structural-engineering matrix from the Harwell-Boeing collection.
The Matrix Market file used here was obtained from the NIST Matrix Market
archive:

https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc2/bcsstk14.mtx.gz

NIST Matrix Market: https://math.nist.gov/MatrixMarket/

The file is real and symmetric, with dimensions 1806 x 1806 and 32630 stored
nonzeros. After symmetric expansion, the CSR matrix has 63454 nonzeros.
The committed file SHA-256 is
`68e263d540c7be28aa9345387118e47201a6b935d3443fb98d0a8cac7731efaa`.

Please cite the Matrix Market collection when redistributing or reporting
results from this matrix:

R. F. Boisvert, R. Pozo, K. Remington, R. Barrett, and J. J. Dongarra,
"Matrix Market: A Web Resource for Test Matrix Collections,"
in *Quality of Numerical Software: Assessment and Enhancement*,
Chapman & Hall, 1997.

## Expanded benchmark set

The following additional matrices were selected from the NIST Matrix Market
archive and cross-checked against the SuiteSparse Matrix Collection pages:

| Name | Shape | Stored nnz | Expanded CSR nnz | Role |
| --- | --- | ---: | ---: | --- |
| nos5 | 468 x 468 | 2820 | 5172 | small SPD structural, relatively regular rows |
| west0479 | 479 x 479 | 1910 | 1910 | nonsymmetric, irregular rows |
| ash219 | 219 x 85 | 438 | 438 | rectangular pattern matrix |
| bcsstk13 | 2003 x 2003 | 42943 | 83883 | longer rows, max 95 |
| gemat11 | 4929 x 4929 | 33185 | 33185 | nonsymmetric power network, short rows |
| bcsstk17 | 10974 x 10974 | 219812 | 428650 | larger structural matrix |

SuiteSparse currently licenses collection matrices under CC-BY 4.0 and asks
users to cite the collection. These extra files are not committed here.
Download them with:

```bash
python scripts/download_matrices.py --dest data/matrices
python scripts/characterize_matrix.py --matrix data/matrices/west0479.mtx
```

The download script verifies SHA-256 checksums recorded in the manifest,
writes only the requested destination, and does not delete existing files.

## SuiteSparse evaluation set

[suitesparse_manifest.json](suitesparse_manifest.json) lists eight larger
matrices (0.96 to 4.3 million nonzeros) used by the SpMV and SpMM study in
[reports/suitesparse_study.md](../../reports/suitesparse_study.md). Each entry
records the source page, archive and `.mtx` SHA-256, row statistics, and whether
the matrix is used for tuning or held out. The matrices are not committed:

```bash
python scripts/download_matrices.py --dest data/matrices \
  --manifest data/matrices/suitesparse_manifest.json
```

## Statistics and citation

Structural statistics for the NIST matrices are in
[characterization.json](characterization.json). Those numbers describe sparsity
pattern only. They are not performance results.

Cite:

- T. A. Davis and Y. Hu, "The University of Florida Sparse Matrix Collection,"
  ACM Transactions on Mathematical Software, 38(1), 2011.
- I. S. Duff, R. G. Grimes, and J. G. Lewis, "Sparse matrix test problems,"
  ACM Transactions on Mathematical Software, 15(1):1-14, 1989.
