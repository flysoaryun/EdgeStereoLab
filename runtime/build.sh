#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${RKNN_SDK:?Set RKNN_SDK to the absolute path of librknn_api}"
"${CXX:-g++}" -std=c++17 -O3 -fPIC -shared -mcpu=cortex-a76 -march=armv8.2-a+fp16 \
    -ffast-math -fopenmp -I"$RKNN_SDK/include" native/sprint.cpp native/neon.cpp \
    -L"$RKNN_SDK/aarch64" -lrknnrt -o libedge.so
