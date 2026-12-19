# 并行分布式计算课设

这个仓库是我这次课设做完后整理的代码、实测数据和实验报告。必做选了题目 1 和题目 3，选做做了 MPI + CUDA 异构矩阵乘法。

| 目录 | 内容 |
|------|------|
| [`pj1/`](pj1/) | 题目 1：OpenMP 多线程并行归并排序 |
| [`pj3/`](pj3/) | 题目 3：PySpark MapReduce 倒排索引 |
| [`optional/`](optional/) | 选作：MPI + CUDA 异构并行矩阵乘法 |

每个目录里都有源码、`README.md`、实测 CSV、实验报告，以及报告用的图。

## 仓库结构

```text
.
├── README.md
├── pj1/
│   ├── parallel_mergesort.cpp
│   ├── results_pj1.csv
│   ├── 实验报告.md
│   └── figures/
├── pj3/
│   ├── spark_inverted_index.py
│   ├── bench_spark.sh
│   ├── results_pj3.csv
│   ├── 实验报告.md
│   ├── figures/
│   └── out/sample_index_snippet.txt
└── optional/
    ├── main_mpi.cpp
    ├── cuda_kernels.cu
    ├── cuda_kernels.h
    ├── Makefile
    ├── run_checks.sh
    ├── run_bench.sh
    ├── results_opt.csv
    ├── checks.log
    ├── 实验报告.md
    └── figures/
```

## 题目 1：并行归并排序

我用 C++ 和 OpenMP 实现。先按线程数把数组切开，各段自己排序，再自底向上做并行归并。归并函数是自己写的，没有调用完整的并行排序库。

编译：

```bash
cd pj1
g++ -O2 -fopenmp -o parallel_mergesort parallel_mergesort.cpp
```

运行和正确性检查：

```bash
./parallel_mergesort 1000000 4 42 --check
```

通过时会打印 `sorted=yes`。我测了 N = 1K、10K、100K、1M、10M，线程数 1、2、4、8、16。10M、16 线程时，相对 1 线程大约快 4.21 倍。详细表格和图在 [`pj1/实验报告.md`](pj1/实验报告.md)。

## 题目 3：倒排索引

我用 PySpark 按 MapReduce 的方式写倒排索引。切词、Mapper、Reducer 和输出格式都在 `spark_inverted_index.py` 里。Spark 只提供 `flatMap`、`reduceByKey`、`groupByKey`。

需要 Python、Java 和 PySpark。正确性检查：

```bash
cd pj3
python spark_inverted_index.py --check
```

生成语料并建索引：

```bash
python spark_inverted_index.py --gen 100000 --gen-file data/bench_100000.txt --gen-only
python spark_inverted_index.py --input data/bench_100000.txt --master "local[4]" --output out/index.txt
```

输出格式是 `word<TAB>doc_a:count,doc_b:count`。批量测速脚本是 `bench_spark.sh`，当时按服务器上的 conda 环境写的；如果换机器，先改脚本里的环境路径。我测了文档数 1K 到 1M，以及 `local[1/2/4/8]`。100K、`local[8]` 相对 `local[1]` 大约快 4.17 倍。报告在 [`pj3/实验报告.md`](pj3/实验报告.md)。

## 选作：MPI + CUDA 矩阵乘法

我自己写了 CPU 串行、OpenMP、CUDA 32×32 分块核函数，以及 MPI 的行划分和通信。每个 MPI 进程绑定一张 GPU。矩阵乘没有用 cuBLAS。

需要 MPI、CUDA 和 OpenMP。编译：

```bash
cd optional
make
```

`Makefile` 默认指向我当时服务器上的 Open MPI 和 CUDA 路径。换环境时改 `MPI`、`CUDA` 即可。

正确性检查：

```bash
mpirun -np 4 ./mpi_cuda_mm --check 512
```

通过时打印 `ok=yes`。批量测速：

```bash
./run_bench.sh
```

我测了 N = 512、1024、2048，进程数 1、2、4。N = 2048 时，单卡含传输相对 CPU 串行大约快 86 倍，把 MPI 通信算进去后端到端大约快 69 倍。当时 GPU 是共享的，多进程后通信占比升高，端到端时间几乎不再下降。报告在 [`optional/实验报告.md`](optional/实验报告.md)。

## 说明

- 报告和 CSV 里的时间是当时在 Linux 服务器上测到的。换机器后数字会变，但程序和检查流程可以按上面的命令重跑。
- 服务器上的实验目录和 conda 环境已经清掉了，仓库里保留的是代码、结果和报告。
