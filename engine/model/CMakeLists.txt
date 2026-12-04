add_library(q4_model STATIC engine.cpp)
target_link_libraries(q4_model PUBLIC q4_comm q4_kernels q4_ple q4_weights CUDA::cudart)

add_executable(golden_verify golden_verify.cpp)
target_link_libraries(golden_verify PRIVATE q4_model)
