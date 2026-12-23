// Instantiates one emitted DSL kernel so that nvcc and ptxas report on it:
//   -include kernel.cuh -DKERNEL=<kernel_name> -DSCALAR=<float|double>
template __global__ void sparse::dsl::KERNEL<SCALAR>(sparse::Index, const sparse::Index*,
                                                     const sparse::Index*, const SCALAR*,
                                                     const SCALAR*, SCALAR*);
