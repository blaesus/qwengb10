add_library(q4_weights STATIC loader.cpp)
target_link_libraries(q4_weights PUBLIC CUDA::cudart)

add_executable(q4w_convert convert.cpp)
add_executable(q4w_verify verify.cpp)
