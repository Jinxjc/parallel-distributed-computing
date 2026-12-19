# MPI + CUDA heterogeneous matrix multiplication (course optional sample)
#
# Environment (server):
#   Open MPI 5.0.11 at /data/xyh/conda_envs/opt_mpi  (mpicc / mpicxx / mpirun)
#   CUDA 12.8           at /usr/local/cuda-12.8         (nvcc, RTX 3090 => sm_86)

MPI   ?= /data/xyh/conda_envs/opt_mpi
CUDA  ?= /usr/local/cuda-12.8

# The conda Open MPI wrapper was configured for a conda cross-compiler that is
# not present; point it at the system g++.
export OMPI_CXX = g++

CXX      = $(MPI)/bin/mpicxx
NVCC     = $(CUDA)/bin/nvcc
ARCH     = sm_86

CXXFLAGS = -O3 -fopenmp -I$(CUDA)/include
NVFLAGS  = -O3 -arch=$(ARCH)

LDFLAGS  = -O3 -fopenmp -Wl,-rpath,$(CUDA)/lib64
LIBS     = -L$(CUDA)/lib64 -lcudart

OBJS = main_mpi.o cuda_kernels.o

all: mpi_cuda_mm

main_mpi.o: main_mpi.cpp cuda_kernels.h
	$(CXX) $(CXXFLAGS) -c main_mpi.cpp -o main_mpi.o

cuda_kernels.o: cuda_kernels.cu cuda_kernels.h
	$(NVCC) $(NVFLAGS) -c cuda_kernels.cu -o cuda_kernels.o

mpi_cuda_mm: $(OBJS)
	$(CXX) $(LDFLAGS) -o mpi_cuda_mm $(OBJS) $(LIBS)

clean:
	rm -f *.o mpi_cuda_mm

.PHONY: all clean