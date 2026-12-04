add_library(q4_comm STATIC tp2.cpp tp2.cu)
target_link_libraries(q4_comm PUBLIC CUDA::cudart CUDA::cuda_driver ibverbs Threads::Threads)

add_executable(tp2_bench tp2_bench.cu)
target_link_libraries(tp2_bench PRIVATE q4_comm q4_weights)
