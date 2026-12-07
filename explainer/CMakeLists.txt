cmake_minimum_required(VERSION 3.5)
project(explainer CXX)

option(CXX "enable C++ compilation" ON)
set(CMAKE_CXX_STANDARD 17)
add_compile_options(-O3 -fvisibility=hidden )

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR})
find_package(GUROBI REQUIRED)
find_package(Threads REQUIRED)
include_directories(${GUROBI_INCLUDE_DIRS})

if(BUILD_TS_EXPLAINER)
    add_executable(${PROJECT_NAME} src/main.cpp src/explainer.cpp src/bnb.cpp src/ensemble.cpp src/options.cpp src/mip.cpp src/hitting_set.cpp src/task.cpp src/ts_explainer.cpp)
else()
    add_executable(${PROJECT_NAME} src/main.cpp src/explainer.cpp src/bnb.cpp src/ensemble.cpp src/options.cpp src/mip.cpp src/hitting_set.cpp src/task.cpp)
endif()

target_include_directories(${PROJECT_NAME} PRIVATE ./)
target_link_libraries(${PROJECT_NAME} PRIVATE ${GUROBI_CXX_LIBRARY} ${GUROBI_LIBRARY})
target_link_libraries(${PROJECT_NAME} PRIVATE stdc++fs)
target_link_libraries(${PROJECT_NAME} PRIVATE Threads::Threads)

if (BUILD_TS_EXPLAINER)
    add_definitions(-DBUILD_TS_EXPLAINER)
    find_package(Python 3.8 EXACT COMPONENTS Interpreter Development REQUIRED) 
    target_include_directories(${PROJECT_NAME} PRIVATE ${Python_INCLUDE_DIRS})
    target_link_libraries(${PROJECT_NAME} PRIVATE ${Python_LIBRARIES})
endif()