from pyspark.sql import SparkSession
import pandas as pd

from src.data_processing import process_month_data
from src.seasonal_utils import build_seasonal_datasets
from src.drift_detection import run_drift_tests


spark = SparkSession.builder \
    .appName("SeasonalDriftDetection") \
    .getOrCreate()

print("Spark started")

# Load monthly data
monthly_dfs = {}

for m in range(1, 13):

    month_str = str(m).zfill(2)
    path = f"data/yellow_tripdata_2019-{month_str}.parquet"

    df = process_month_data(spark, path, m)

    monthly_dfs[f"df_{m}"] = df


# Build seasonal datasets
seasonal_dfs = build_seasonal_datasets(monthly_dfs)


# Drift detection
results = []

seasons = list(seasonal_dfs.keys())

for i in range(len(seasons)):
    for j in range(i + 1, len(seasons)):

        s1 = seasons[i]
        s2 = seasons[j]

        drift_result = run_drift_tests(
            seasonal_dfs[s1],
            seasonal_dfs[s2],
            "trip_count"
        )

        results.append({
            "Season_1": s1,
            "Season_2": s2,
            **drift_result
        })


drift_table = pd.DataFrame(results)

print("\nSeasonal Drift Report")
print(drift_table)