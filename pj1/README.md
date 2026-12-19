# 题目1：多线程并行归并排序

我用 OpenMP 写的并行归并排序。先按线程数把数组切开，各段自己排序，再自底向上做并行归并。

## 编译

Linux：

```bash
g++ -O2 -fopenmp -o parallel_mergesort parallel_mergesort.cpp
```

Windows：

```bat
g++ -O2 -fopenmp -o parallel_mergesort.exe parallel_mergesort.cpp
```

## 运行

```bash
./parallel_mergesort <N> <threads> [seed] [--check]
./parallel_mergesort 1000000 4 42 --check
```

加上 `--check` 后，程序会和 `std::sort` 的结果逐个比较。通过时打印 `sorted=yes`，退出码为 0。

## 结果文件

- `results_pj1.csv`：服务器实测，含每次时间和中位数汇总
- `实验报告.md`：实验报告
- `figures/`：报告用图
