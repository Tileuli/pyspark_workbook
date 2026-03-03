import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import pandas as pd
import os

spark = SparkSession.builder \
    .appName("SelfGuidedWorkbook") \
    .config("spark.sql.shuffle.partitions", "5") \
    .config("spark.ui.port", "4040") \
    .config("spark.sql.adaptive.enabled", "false") \
    .config("spark.sql.warehouse.dir", os.path.abspath("spark-warehouse")) \
    .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.LocalFileSystem") \
    .config("spark.hadoop.fs.hdfs.impl", "org.apache.hadoop.fs.LocalFileSystem") \
    .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
    .getOrCreate()

print("✅ Spark session created")
print("📊 Spark UI: http://localhost:4040")
print(f"🔧 Shuffle partitions: {spark.conf.get('spark.sql.shuffle.partitions')}")

print("\n📥 Loading data files...")
books_df = spark.read.csv('books_data.csv', header=True, inferSchema=True)
categories_df = spark.read.csv('category_map.csv', header=True, inferSchema=True)

print(f"\n📊 Books dataset: {books_df.count():,} rows")
print(f"📊 Categories dataset: {categories_df.count()} rows")

print("\n👀 First 5 rows of books data:")
books_df.show(5, truncate=False)

print("\n👀 Category mapping:")
categories_df.show()

print("\n⭐ Adding rating column with NULL values...")
books_df = books_df.withColumn('rating', 
                               F.when(F.rand() > 0.3, F.rand() * 5).otherwise(None))

null_count = books_df.filter(F.col('rating').isNull()).count()
print(f"📊 NULL ratings before cleaning: {null_count:,} ({null_count/books_df.count()*100:.1f}%)")

avg_rating = books_df.select(F.avg('rating')).collect()[0][0]
print(f"📊 Average rating: {avg_rating:.2f}")

books_df = books_df.fillna({'rating': avg_rating})

null_count = books_df.filter(F.col('rating').isNull()).count()
print(f"✅ NULL ratings after cleaning: {null_count}")

print("\n💰 Filtering books with price < $15...")
books_before = books_df.count()
books_df = books_df.filter(F.col('price') >= 15)
books_after = books_df.count()
print(f"📊 Books before filter: {books_before:,}")
print(f"📊 Books after filter: {books_after:,}")
print(f"✅ Removed: {books_before - books_after:,} books")

print("\n🔗 Performing INNER JOIN...")
inner_join_df = books_df.join(categories_df, "category_id", "inner")
print(f"📊 Inner Join count: {inner_join_df.count():,}")
print("\n👀 Inner Join results (first 5 rows):")
inner_join_df.select('book_id', 'title', 'category_name', 'price', 'rating').show(5)

print("\n🔗 Performing LEFT JOIN...")
left_join_df = books_df.join(categories_df, "category_id", "left")
print(f"📊 Left Join count: {left_join_df.count():,}")
print(f"📊 Original books count: {books_df.count():,}")
print("\n✅ Left Join count matches original books count because LEFT JOIN keeps all books")

null_cats = left_join_df.filter(F.col('category_name').isNull()).count()
print(f"📊 Books with no matching category: {null_cats:,}")

print("\n🔗 Performing LEFT ANTI JOIN (find books with missing categories)...")
left_anti_df = books_df.join(categories_df, "category_id", "left_anti")
missing_count = left_anti_df.count()
print(f"📊 Books with missing categories: {missing_count:,}")

if missing_count > 0:
    print("\n📋 Missing category IDs:")
    left_anti_df.groupBy('category_id').count().orderBy('category_id').show()

print("\n📝 RESEARCH QUESTION: Left Anti vs Left Outer")
print("   • LEFT OUTER JOIN: Returns all rows from left table, with NULLs where no match")
print("   • LEFT ANTI JOIN: Returns ONLY rows from left table with NO match")
print("   • Use LEFT ANTI to find invalid/missing references")

print("\n💰 Total revenue by category ID:")
revenue_by_cat = books_df.groupBy("category_id") \
    .agg(F.sum("price").alias("total_revenue")) \
    .orderBy(F.col("total_revenue").desc())
revenue_by_cat.show()

books_with_cats = books_df.join(categories_df, "category_id", "inner")

print("\n📊 Category statistics with names:")
category_stats = books_with_cats.groupBy("category_name") \
    .agg(
        F.sum("price").alias("total_revenue"),
        F.avg("rating").alias("avg_rating"),
        F.count("book_id").alias("book_count"),
        F.avg("price").alias("avg_price")
    ) \
    .orderBy(F.col("total_revenue").desc())
category_stats.show(truncate=False)

print("\n🏆 Top 3 highest-rated books in each category:")

window_spec = Window.partitionBy("category_name").orderBy(F.col("rating").desc())

ranked_books = books_with_cats.withColumn("rank", F.row_number().over(window_spec))

top_3_per_category = ranked_books.filter(F.col("rank") <= 3) \
    .select("category_name", "title", "rating", "rank") \
    .orderBy("category_name", "rank")

top_3_per_category.show(30, truncate=False)

print("\n📊 Check Spark UI at http://localhost:4040 for DAG visualization")
print("🔧 Shuffle partitions are set to 5 as required")

print("\n📊 Generating final report...")

final_report = books_with_cats.groupBy("category_name") \
    .agg(
        F.count("book_id").alias("total_books"),
        F.max("price").alias("most_expensive_price"),
        F.avg("price").alias("average_price"),
        F.sum("price").alias("total_revenue"),
        F.avg("rating").alias("average_rating")
    ) \
    .orderBy(F.col("total_books").desc())

print("\n✅ FINAL REPORT:")
print("-" * 50)
final_report.show(truncate=False)

your_name = "Tileuli_Melis"
folder_name = f'Final_Report_{your_name}'
output_file = f'Final_Report_{your_name}.csv'

print(f"\n💾 Exporting report to folder: {folder_name}/")

if not os.path.exists(folder_name):
    os.makedirs(folder_name, exist_ok=True)
    print(f"✅ Created folder: {folder_name}")

print("\n📥 Converting to pandas and saving...")
final_report_pd = final_report.toPandas()
final_report_pd.to_csv(os.path.join(folder_name, output_file), index=False)

total_books = books_with_cats.count()
total_revenue = books_with_cats.select(F.sum("price")).collect()[0][0]
avg_book_price = books_with_cats.select(F.avg("price")).collect()[0][0]
avg_rating_all = books_with_cats.select(F.avg("rating")).collect()[0][0]

print(f"📊 Total books processed: {total_books:,}")
print(f"💰 Total revenue: ${total_revenue:,.2f}")
print(f"💵 Average book price: ${avg_book_price:.2f}")
print(f"⭐ Average rating: {avg_rating_all:.2f}")
print(f"📁 Output file: {output_file}")
print(f"📁 Output folder: {folder_name}")

try:
    for i in range(60, 0, -1):
        print(f"\rTime remaining: {i} seconds", end="", flush=True)
        time.sleep(1)
except KeyboardInterrupt:
    print("\n\nInterrupted by user")

spark.stop()