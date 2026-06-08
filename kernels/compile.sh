#!/bin/bash
# Maxwell sm_5.2 build (Tesla M40, M60, GTX 970/980, Quadro M5000, etc).
# Produces SASS optimized for Maxwell architecture.
nvcc -std=c++17 -Xcudafe --diag_suppress=177 \
     --compiler-options -fPIC -lineinfo --shared \
     bitnet_kernels.cu -lcuda \
     -gencode=arch=compute_52,code=sm_52 \
     -gencode=arch=compute_52,code=compute_52 \
     -o libbitnet.so


