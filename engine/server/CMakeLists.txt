add_executable(qwengb10 main.cpp)
target_link_libraries(qwengb10 PRIVATE q4_model q4_kernels q4_ple q4_weights CUDA::cudart Threads::Threads)
