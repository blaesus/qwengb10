add_library(q4_kernels STATIC
  gemm_gemv.cu
  norm_hc_ple.cu
  deltanet.cu
  qsa_attn.cu
  moe.cu
  sampler.cu
  vision.cu
)
target_link_libraries(q4_kernels PUBLIC q4_weights CUDA::cudart)
