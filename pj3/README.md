# 题目3：MapReduce 倒排索引

我用 PySpark 写的倒排索引。切词、Mapper、Reducer 和输出格式都在 `spark_inverted_index.py` 里，Spark 只负责 `flatMap`、`reduceByKey`、`groupByKey` 这些基本操作。

## 环境

服务器上我用的是 `/data/xyh/conda_envs/pj_spark`，里面有 Python 3.10、OpenJDK 17 和 PySpark。

## 运行

```bash
python spark_inverted_index.py --check
python spark_inverted_index.py --gen 100000 --gen-file data/bench_100000.txt --gen-only
python spark_inverted_index.py --input data/bench_100000.txt --master 'local[4]' --output out/index.txt
```

`--check` 用一组小样例核对倒排结果。输出格式是：

```text
word<TAB>doc_a:count,doc_b:count
```

## 批量测速

```bash
bash bench_spark.sh
```

会生成 `results_pj3.csv`。报告在 `实验报告.md`，图在 `figures/`，输出片段在 `out/sample_index_snippet.txt`。
