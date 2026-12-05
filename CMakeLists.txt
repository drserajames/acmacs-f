# Build entry point for scikit-build-core.
#
# LANGUAGES NONE: the top level needs no compiler. cpp/CMakeLists.txt enables C++ for the
# optimiser core, which af cannot make a map without.
cmake_minimum_required(VERSION 3.26)
project(acmacs_f LANGUAGES NONE)

add_subdirectory(fonts)   # the figure fonts, fetched (fonts/CMakeLists.txt)
add_subdirectory(cpp)
