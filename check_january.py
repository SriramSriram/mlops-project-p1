from pyspark.sql import SparkSession
from pyspark.sql.functions import month, col
from src.data_processing import process_month_data

# Start Spark
spark = SparkSession.builder \
    .appName("CheckJanuaryData") \
    .getOrCreate()

# Recreate df_1 exactly like your pipeline
df_1 = process_month_data(
    spark,
    "data/yellow_tripdata_2019-01.parquet",
    1
)

# Extract month from pickup_hour
df_check = df_1.withColumn(
    "month_check",
    month(col("pickup_hour"))
)

# Show distinct months present
print("Months present in df_1:")
df_check.select("month_check").distinct().show()

# If any other months exist
print("Record count by month:")
df_check.groupBy("month_check").count().show()