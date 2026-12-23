# CSR SpMV, FP32, 8 lanes per row.
operation = spmv
scalar = fp32
index = int32
format = csr
schedule = subwarp_per_row
lanes_per_row = 8
reduction = shuffle_down
block_size = 128
index_base = 0
