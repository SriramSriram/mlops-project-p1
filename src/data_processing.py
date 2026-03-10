from pyspark.sql.functions import col, month, date_trunc, count, lag, avg, when
from pyspark.sql.window import Window


def process_month_data(spark, input_path, month_number):

    # Step 1: Read parquet file
    df = spark.read.parquet(input_path)

    # Step 2: Filter required month
    df = df.filter(month(col("tpep_pickup_datetime")) == month_number)

    # Step 3: Create pickup_hour column
    df = df.withColumn(
        "pickup_hour",
        date_trunc("hour", col("tpep_pickup_datetime"))
    )

    # Step 4: Extract month
    df = df.withColumn(
        "month",
        month(col("pickup_hour"))
    )

    # Step 5: Create season column
    df = df.withColumn(
        "season",
        when(col("month").isin([12, 1, 2]), "Winter")
        .when(col("month").isin([3, 4, 5]), "Spring")
        .when(col("month").isin([6, 7, 8]), "Summer")
        .otherwise("Fall")
    )

    # Step 6: Aggregate trip demand
    demand_df = df.groupBy(
        "PULocationID",
        "pickup_hour",
        "month",
        "season"
    ).agg(
        count("*").alias("trip_count")
    )

    # Step 7: Window specification
    window_spec = Window.partitionBy("PULocationID").orderBy("pickup_hour")

    # Step 8: Lag features
    demand_df = demand_df.withColumn(
        "lag_1",
        lag("trip_count", 1).over(window_spec)
    )

    demand_df = demand_df.withColumn(
        "lag_2",
        lag("trip_count", 2).over(window_spec)
    )

    demand_df = demand_df.withColumn(
        "lag_24",
        lag("trip_count", 24).over(window_spec)
    )

    # Step 9: Rolling average demand
    demand_df = demand_df.withColumn(
        "rolling_mean_24",
        avg("trip_count").over(
            window_spec.rowsBetween(-24, -1)
        )
    )

    # Step 10: Remove null rows
    demand_df = demand_df.dropna()

    print(f"Processed month {month_number}")

    return demand_df