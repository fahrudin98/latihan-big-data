"""
Latihan: mengatasi data skew di Apache Spark (materi Sesi 2, slide 34-35).

Data buatan: transaksi, dengan satu akun yang menguasai 80% baris.
Tiga cara join dibandingkan:
  1. bawaan : AQE mati, tanpa perbaikan
  2. AQE    : Spark memecah partisi yang terlalu besar secara otomatis
  3. salting: kunci dipecah manual dengan angka acak

Cara menjalankan:
  pip install pyspark        (perlu Java 17 atau lebih baru)
  python latihan_data_skew.py
"""
import time
from pyspark.sql import SparkSession, functions as F

JUMLAH_BARIS = 3_000_000   # coba ubah
PORSI_SKEW = 0.8           # coba ubah: 0.5, 0.9
SALT = 8                   # coba ubah: 4, 16
PARTISI = 8

spark = (SparkSession.builder.master("local[*]").appName("latihan-data-skew")
         .config("spark.sql.shuffle.partitions", PARTISI)
         .config("spark.sql.autoBroadcastJoinThreshold", -1)  # paksa shuffle join
         .config("spark.sql.adaptive.coalescePartitions.enabled", "false")
         .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "4MB")
         .config("spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes", "4MB")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

transaksi = (spark.range(JUMLAH_BARIS)
    .withColumn("akun", F.when(F.rand(1) < PORSI_SKEW, F.lit(0))
                         .otherwise((F.rand(2) * 10_000).cast("int")))
    .withColumn("nilai", F.rand(3) * 100)).cache()
akun = spark.range(10_000).select(F.col("id").cast("int").alias("akun"),
                                  (F.col("id") % 5).alias("wilayah")).cache()
transaksi.count(); akun.count()


def join_biasa():
    return transaksi.join(akun, "akun")


def join_salting():
    kiri = transaksi.withColumn("salt", (F.rand(4) * SALT).cast("int"))
    kanan = akun.withColumn("salt", F.explode(F.array(*[F.lit(i) for i in range(SALT)])))
    return kiri.join(kanan, ["akun", "salt"])


def ukur(nama, buat, aqe):
    spark.conf.set("spark.sql.adaptive.enabled", aqe)
    spark.conf.set("spark.sql.adaptive.skewJoin.enabled", aqe)
    # jumlah baris yang dikerjakan setiap task setelah join
    baris = sorted(buat().rdd.mapPartitions(lambda b: [sum(1 for _ in b)]).collect())
    mulai = time.time()
    buat().select(F.sha2(F.col("nilai").cast("string"), 512).alias("h")).write.format("noop").mode("overwrite").save()
    detik = time.time() - mulai
    rata = sum(baris) / len(baris)
    print(f"{nama:8s} | task: {len(baris):3d} | task terberat: {baris[-1]:>9,} baris "
          f"| {baris[-1] / rata:4.1f}x rata-rata | {detik:5.1f} detik | total: {sum(baris):,}")


print(f"\nBaris: {JUMLAH_BARIS:,} | porsi akun terbesar: {PORSI_SKEW:.0%} | salt: {SALT}")
# pemanasan: jalankan sekali dulu agar waktu cara pertama tidak dirugikan
join_biasa().select(F.sha2(F.col("nilai").cast("string"), 512)).write.format("noop").mode("overwrite").save()

ukur("bawaan", join_biasa, "false")
ukur("AQE", join_biasa, "true")
ukur("salting", join_salting, "false")
spark.stop()
