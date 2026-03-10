from pyspark.sql import SparkSession
from src.data_processing import process_month_data
from src.model_training import train_model


spark = SparkSession.builder \
    .appName("TaxiDemandPrediction") \
    .getOrCreate()

spark.conf.set("spark.sql.shuffle.partitions", "20")
print("Spark started")

monthly_dfs = {}

for m in range(1, 13):

    month_str = str(m).zfill(2)

    path = f"data/yellow_tripdata_2019-{month_str}.parquet"

    print(f"\nProcessing: {path}")

    df_month = process_month_data(spark, path, m)

    df_month = df_month.cache()

    monthly_dfs[f"df_{m}"] = df_month


print("\nAll months processed successfully")

# Combine all months
full_df = None

for df in monthly_dfs.values():

    if full_df is None:
        full_df = df
    else:
        full_df = full_df.unionByName(df)

print("Training model on full dataset")

# Reduce dataset size for training
sample_df = full_df.sample(fraction=0.005, seed=42)

print("Training model on sampled dataset")

train_model(sample_df)

spark.stop()