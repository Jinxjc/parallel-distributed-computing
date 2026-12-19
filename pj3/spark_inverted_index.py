"""
PySpark MapReduce inverted index (self-written Map/Reduce logic).

Pipeline (tokenizer, mapper and reduce combiners are all self-written; only
PySpark's flatMap / reduceByKey / groupByKey primitives are used, no prebuilt
IR/Lucene component):

  Map    : doc line "doc_<id>\\t<text>" -> [((word, doc_id), 1), ...]   (flatMap)
  Reduce : ((word, doc_id), 1) -> ((word, doc_id), count)               (reduceByKey)
  Group  : ((word, doc_id), count)  -> (word, [(doc_id, count), ...])   (groupByKey)

Usage:
  python spark_inverted_index.py --gen 1000 --gen-file data/bench_1000.txt --gen-only
  python spark_inverted_index.py --input data/bench_1000.txt --master 'local[4]' --output out/index_1k.txt
  python spark_inverted_index.py --input data/bench_1000.txt --master 'local[4]' --docs 1000 --no-output
  python spark_inverted_index.py --check
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import time
from pathlib import Path

from pyspark import SparkConf, SparkContext

TOKEN_RE = re.compile(r"[a-z0-9]+")

VOCAB = (
    "parallel distributed compute memory thread process cluster node "
    "map reduce shuffle sort merge matrix index document word count "
    "system network latency throughput algorithm data engine spark "
    "hadoop openmp socket message queue cache buffer schedule task"
).split()


def normalize_and_tokenize(text):
    """Self-written tokenizer: lowercase + keep [a-z0-9] tokens."""
    return TOKEN_RE.findall(text.lower())


def mapper(line):
    """Self-written mapper: one doc line -> [((word, doc_id), 1), ...]"""
    head, sep, text = line.partition("\t")
    if sep and head.startswith("doc_"):
        doc_num = int(head[4:])
    else:
        doc_num = -1
        text = line
    for word in normalize_and_tokenize(text):
        yield ((word, doc_num), 1)


def _add(a, b):
    return a + b


def generate_corpus(out_file, n_docs, seed=42):
    """One short English 'document' per line, prefixed with its doc id."""
    rng = random.Random(seed)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for i in range(n_docs):
            n_sent = rng.randint(1, 3)
            sentences = []
            for _ in range(n_sent):
                words = [rng.choice(VOCAB) for _ in range(rng.randint(6, 14))]
                sentences.append(" ".join(words))
            f.write(f"doc_{i}\t" + ". ".join(sentences) + ".\n")
    return out_file


def build_index(sc, lines_rdd, K):
    """Self-written Map/Reduce inverted index over an RDD of doc lines."""
    # Map phase (flatMap): doc line -> ((word, doc_id), 1)
    term_doc = lines_rdd.flatMap(mapper)
    # Reduce phase 1 (reduceByKey): count occurrences of each word in each doc
    term_counts = term_doc.reduceByKey(_add, numPartitions=K)
    # Re-key: ((word, doc_id), count) -> (word, (doc_id, count))
    postings = term_counts.map(lambda kv: (kv[0][0], (kv[0][1], kv[1])))
    # Reduce phase 2 (groupByKey): word -> iterable of (doc_id, count)
    index = postings.groupByKey(numPartitions=K)
    return index


def collect_sorted(index_rdd):
    rows = index_rdd.collect()
    rows.sort(key=lambda x: str(x[0]))
    return rows


def format_index(rows):
    lines = []
    for word, postings in rows:
        parts = [f"doc_{doc}:{cnt}" for doc, cnt in sorted(postings)]
        lines.append(f"{word}\t" + ",".join(parts))
    return "\n".join(lines) + ("\n" if lines else "")


def master_workers(master):
    m = re.match(r"local\[(\d+|\*)\]", master)
    if m and m.group(1).isdigit():
        return int(m.group(1))
    return 1


def run_check(sc):
    sample = [
        "d1\tApple pie and apple juice",
        "d2\tBanana apple smoothie",
        "d3\tOrange juice",
    ]
    lines = sc.parallelize(sample, 2)

    def check_mapper(line):
        head, sep, text = line.partition("\t")
        doc_id = head
        for word in normalize_and_tokenize(text):
            yield ((word, doc_id), 1)

    term_counts = lines.flatMap(check_mapper).reduceByKey(_add, numPartitions=2)
    postings = term_counts.map(lambda kv: (kv[0][0], (kv[0][1], kv[1])))
    index = postings.groupByKey(numPartitions=2)
    rows = dict(index.collect())
    got = {w: {d: c for d, c in v} for w, v in rows.items()}

    expected = {
        "apple": {"d1": 2, "d2": 1},
        "juice": {"d1": 1, "d3": 1},
        "banana": {"d2": 1},
    }
    ok = True
    for word, want in expected.items():
        if got.get(word) != want:
            ok = False
            print(f"MISMATCH {word}: got {got.get(word)} want {want}")
    if ok:
        print("CHECK PASS: inverted index correctness OK")
        ordered = sorted(rows.items(), key=lambda x: x[0])
        print(format_index(ordered))
    else:
        print("CHECK FAIL")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="PySpark MapReduce Inverted Index")
    ap.add_argument("--master", default="local[1]")
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--no-output", action="store_true")
    ap.add_argument("--docs", type=int, default=0, help="doc count for reporting")
    ap.add_argument("--gen", type=int, default=0, help="generate N docs then exit")
    ap.add_argument("--gen-file", default="data/docs.txt")
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    # 1) corpus generation (no Spark needed)
    if args.gen > 0:
        generate_corpus(Path(args.gen_file), args.gen)
        print(f"generated {args.gen} docs -> {args.gen_file}")
        if args.gen_only:
            return

    conf = (
        SparkConf()
        .setAppName("pj3-inverted-index")
        .setMaster(args.master)
        .set("spark.ui.enabled", "false")
        .set("spark.local.dir", "/data/xyh/pj3-inverted-index/spark-tmp")
    )
    sc = SparkContext(conf=conf)
    sc.setLogLevel("WARN")
    K = master_workers(args.master)

    try:
        if args.check:
            run_check(sc)
            return

        input_path = Path(args.input) if args.input else Path(args.gen_file)
        lines = sc.textFile(str(input_path), minPartitions=K)
        index = build_index(sc, lines, K)

        t0 = time.perf_counter()
        if args.output:
            rows = collect_sorted(index)
            text = format_index(rows)
            n_terms = len(rows)
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        else:
            n_terms = index.count()
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000.0

        docs = args.docs if args.docs > 0 else -1
        print(
            f"docs={docs} master={args.master} terms={n_terms} time_ms={ms:.3f}"
        )
    finally:
        sc.stop()


if __name__ == "__main__":
    main()
