add_library(q4_ple STATIC ple_store.cpp)
target_link_libraries(q4_ple PUBLIC Threads::Threads)

add_executable(ple_test ple_test.cpp)
target_link_libraries(ple_test PRIVATE q4_ple q4_weights)
