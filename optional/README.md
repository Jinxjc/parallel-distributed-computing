# 选作：MPI + CUDA 异构并行矩阵乘法

我自己写的双精度矩阵乘：CPU 串行和 OpenMP 做对照，CUDA 分块核函数负责单卡计算，MPI 按行划分，每个进程绑一张 GPU。没有用 cuBLAS。

## 环境

- Open MPI 5.0.11：`/data/xyh/conda_envs/opt_mpi`
- CUDA 12.8：`/usr/local/cuda-12.8`
- GPU：4 张 RTX 3090。测的时候卡上还有别人的进程，时间会受影响。

## 编译

```bash
make
```

## 运行

正确性检查：

```bash
export PATH=/data/xyh/conda_envs/opt_mpi/bin:$PATH
export LD_LIBRARY_PATH=/data/xyh/conda_envs/opt_mpi/lib:/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH
mpirun --allow-run-as-root -np 4 ./mpi_cuda_mm --check 512
```

通过时打印 `ok=yes`。

测速：

```bash
./run_bench.sh
```

会写出 `results_opt.csv`。各列含义见该文件开头的注释，报告在 `实验报告.md`。
