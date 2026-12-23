# CSR SpMV, FP64, one warp per row.
operation spmv
scalar fp64
index int32
format csr
schedule warp_per_row
lanes_per_row 32
reduction shuffle_down
block_size 128
index_base 0
nrows 1806
ncols 1806
