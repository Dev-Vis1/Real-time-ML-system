"""
Synthetic transaction data generator -- Apache Spark (local mode).

Key architecture decisions:
  1. User profiles built in Python/Pandas (10k rows -- small, appropriate for Python)
     then broadcast-joined into Spark to avoid a shuffle.
  2. 5M transactions generated via spark.range() -- Spark owns the loop, not Python.
  3. Fraud injected by flagging 1.5% of rows, then overriding their attributes
     with realistic signals (high amount, foreign country, odd hours).
  4. Velocity signal intentionally NOT injected here -- it is a derived feature
     computed in build_features.py from transaction history (correct pattern).
"""

import ctypes
import ctypes.wintypes
import os
import sys
import time
import random
import pandas as pd


def _win_short_path(long_path: str) -> str:
    """Return the Windows 8.3 short path for *long_path* (no spaces)."""
    buf_size = len(long_path) + 260
    buf = ctypes.create_unicode_buffer(buf_size)
    got = ctypes.windll.kernel32.GetShortPathNameW(long_path, buf, buf_size)
    return buf.value if got else long_path


# Tell PySpark workers to use this venv's Python executable.
# Use the 8.3 short path so spaces in the project directory don't break
# the worker subprocess launch on Windows.
_python_exe = _win_short_path(os.path.abspath(sys.executable))
os.environ["PYSPARK_PYTHON"] = _python_exe          # overrides any existing value
os.environ["PYSPARK_DRIVER_PYTHON"] = _python_exe


def _ensure_winutils() -> str:
    """
    On Windows, Hadoop requires winutils.exe (for chmod on directory creation)
    and hadoop.dll (for NativeIO.Windows.access0 used during Parquet commit).
    Download both once to %TEMP%\\pyspark-winutils\\bin\\ and return the
    hadoop-home path so we can set HADOOP_HOME before the JVM starts.
    """
    import urllib.request
    _home = os.path.join(os.environ.get("TEMP", os.path.expanduser("~")),
                         "pyspark-winutils")
    _bin = os.path.join(_home, "bin")
    os.makedirs(_bin, exist_ok=True)
    # cdarlint/winutils is the canonical community repo for this.
    # hadoop-3.3.5 binaries are API-compatible with Spark 4.0's Hadoop 3.4.x.
    _base = ("https://github.com/cdarlint/winutils/raw/master/"
             "hadoop-3.3.5/bin/")
    for _fname in ("winutils.exe", "hadoop.dll"):
        _target = os.path.join(_bin, _fname)
        if not os.path.isfile(_target):
            print(f"[setup] Downloading {_fname} ...")
            urllib.request.urlretrieve(_base + _fname, _target)
            print(f"[setup] Done.")
    return _home


# MUST be set before SparkSession.getOrCreate() so the JVM subprocess inherits it.
_HADOOP_HOME = _ensure_winutils()
os.environ["HADOOP_HOME"] = _HADOOP_HOME


from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.sql.types import IntegerType, DoubleType

# -- Config -------------------------------------------------------------------
NUM_TRANSACTIONS = 5_000_000
NUM_USERS        = 10_000
NUM_MERCHANTS    = 2_000
FRAUD_RATE       = 0.015
SEED             = 42
OUTPUT_PATH      = "data/raw/transactions.parquet"

CATEGORIES     = ["grocery", "electronics", "travel", "clothing", "restaurants", "utilities"]
COUNTRIES      = ["US", "GB", "CA", "AU", "DE", "FR", "JP", "SG", "NG", "BR"]
HOME_COUNTRIES = COUNTRIES[:5]


# -- Spark session ------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("GenerateTransactions")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.driver.memory", "4g")
    # Java 21 on Windows: Subject.getSubject() was removed -- re-open the module.
    # Also pass hadoop.home.dir as a JVM system property so Shell.<clinit> finds
    # winutils.exe even if the env var is set after class loading.
    .config("spark.driver.extraJavaOptions",
            "--add-opens=java.base/javax.security.auth=ALL-UNNAMED"
            f" -Dhadoop.home.dir={_HADOOP_HOME.replace(chr(92), '/')}")
    # Disable Kerberos; use simple OS-level auth (correct for local dev)
    .config("spark.hadoop.hadoop.security.authentication", "simple")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# Enable Arrow IPC for both createDataFrame and toPandas.
# Set dynamically (after session creation) so SparkSession init is unchanged
# from working runs — prevents the getSubject/ViewFileSystem JVM init issue.
# With Arrow enabled, createDataFrame(pandas_df) uses py4j Arrow IPC instead
# of spawning Python worker subprocesses (which crash on Windows ARM64).
spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")


# -- Step 1: User profiles (Python is correct here) --------------------------
# Small lookup table (~10k rows). Python loop is fine.
# broadcast() sends it to every executor, avoiding a sort-merge shuffle join.
random.seed(SEED)

user_profiles = [
    {
        "user_id":          f"U{i:05d}",
        "home_country":     random.choice(HOME_COUNTRIES),
        "avg_normal_spend": round(random.uniform(20.0, 250.0), 2),
    }
    for i in range(1, NUM_USERS + 1)
]

# With spark.sql.execution.arrow.pyspark.enabled = true, createDataFrame uses
# Arrow IPC (JVM ← Python via py4j socket) instead of Python worker processes.
# This avoids the WinError 10038 crash and the spark.read.parquet temp-file
# workaround that triggers the ViewFileSystem/getSubject JVM error on Java 21.
user_df = spark.createDataFrame(pd.DataFrame(user_profiles)).cache()
user_df.count()  # materialise cache


# -- Step 2: Base transactions via spark.range() -- no Python loop ------------
# spark.range() generates IDs distributed across all cores.
# Spark rand() functions add random columns without leaving the JVM.
epoch_end   = int(time.time())
epoch_start = epoch_end - (90 * 24 * 3600)

categories_arr = F.array(*[F.lit(c) for c in CATEGORIES])
countries_arr  = F.array(*[F.lit(c) for c in COUNTRIES])

df = (
    spark.range(1, NUM_TRANSACTIONS + 1)
    .withColumn("transaction_id",
        F.format_string("TXN_%07d", F.col("id"))
    )
    .withColumn("user_id",
        F.format_string("U%05d", (F.rand(seed=1) * NUM_USERS + 1).cast("int"))
    )
    .withColumn("merchant_id",
        F.format_string("M%05d", (F.rand(seed=2) * NUM_MERCHANTS + 1).cast("int"))
    )
    .withColumn("timestamp",
        F.to_timestamp(
            (F.rand(seed=3) * (epoch_end - epoch_start) + epoch_start).cast("long")
        )
    )
    .withColumn("amount",
        F.round((F.rand(seed=4) * 495.0 + 5.0).cast(DoubleType()), 2)
    )
    .withColumn("merchant_category",
        F.element_at(categories_arr, (F.rand(seed=5) * len(CATEGORIES)).cast("int") + 1)
    )
    .drop("id")
)


# -- Step 3: Join user profiles (broadcast avoids shuffle) -------------------
df = df.join(F.broadcast(user_df), on="user_id", how="left")
df = df.withColumn("country", F.col("home_country"))


# -- Step 4: Inject fraud signals ---------------------------------------------
# Flag 1.5% of rows as fraud candidates first, then override their attributes.
# This is injection pattern (decide label -> manufacture signals), not detection
# pattern (compute signals -> derive label). Correct for synthetic data generation.
df = df.withColumn("_fraud_flag", F.rand(seed=6) < FRAUD_RATE)

# Signal 1 -- High amount: 3-10x the user's normal average spend
df = df.withColumn("amount",
    F.when(
        F.col("_fraud_flag"),
        F.round(F.col("avg_normal_spend") * (F.rand(seed=7) * 7.0 + 3.0), 2)
    ).otherwise(F.col("amount"))
)

# Signal 2 -- Foreign country
df = df.withColumn("country",
    F.when(
        F.col("_fraud_flag"),
        F.element_at(countries_arr, (F.rand(seed=8) * len(COUNTRIES)).cast("int") + 1)
    ).otherwise(F.col("country"))
)

# Signal 3 -- Odd hours: force to 1-4 AM
# Truncate timestamp to midnight, then add 1-4 hours in seconds
df = df.withColumn("timestamp",
    F.when(
        F.col("_fraud_flag"),
        F.to_timestamp(
            F.unix_timestamp(F.date_trunc("day", F.col("timestamp")))
            + (F.rand(seed=9) * 3 * 3600 + 3600).cast("long")
        )
    ).otherwise(F.col("timestamp"))
)

# Signal 4 (velocity) -- NOT injected here.
# Velocity requires a Window over ordered history -- belongs in build_features.py.

df = df.withColumn("is_fraud", F.col("_fraud_flag").cast(IntegerType()))


# -- Step 5: Select final schema, drop working columns -----------------------
final_df = df.select(
    "transaction_id", "user_id", "merchant_id",
    "timestamp", "amount", "merchant_category",
    "country", "is_fraud"
)


# -- Step 6: Write Parquet via PyArrow (driver-side, no Hadoop native IO) ----
# spark.write.parquet() uses Hadoop's FileOutputCommitter which calls
# NativeIO$Windows.access0 on Windows — a JNI call that fails when the JVM
# architecture (ARM64) doesn't match the x64 hadoop.dll binaries.
# toPandas() transfers via Arrow IPC to the driver process (no Python worker
# subprocess), then pyarrow writes directly without any Hadoop involvement.
import pyarrow as pa
import pyarrow.parquet as pq
import shutil

# Remove any existing file or Spark-written directory at the output path
# (Spark writes a directory; pyarrow writes a single file — they conflict).
_out_abs = os.path.abspath(OUTPUT_PATH)
os.makedirs(os.path.dirname(_out_abs), exist_ok=True)
if os.path.isdir(_out_abs):
    shutil.rmtree(_out_abs)
elif os.path.isfile(_out_abs):
    os.remove(_out_abs)
print("[write] Collecting to driver via Arrow IPC …", flush=True)
_pdf = final_df.toPandas()
pq.write_table(
    pa.Table.from_pandas(_pdf, preserve_index=False),
    OUTPUT_PATH,
    compression="snappy",
)
del _pdf


# -- Step 7: Verify from disk (not from the in-memory plan) ------------------
# Use pyarrow to read back — avoids spark.read.parquet() triggering
# ViewFileSystem/Subject.getSubject() on Java 21.
_check = pq.read_table(_out_abs)

print("== Sample rows ==")
print(_check.slice(0, 10).to_pandas().to_string())

total  = len(_check)
frauds = int(_check.column("is_fraud").to_pylist().count(1))

print(f"\nTotal rows : {total:,}")
print(f"Fraud rows : {frauds:,}")
print(f"Fraud rate : {frauds / total * 100:.2f}%")
print(f"Written to : {OUTPUT_PATH}")

spark.stop()