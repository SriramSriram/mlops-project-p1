from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator


def train_model(df):

    print("Starting model training")
    
    df = df.select(
    "PULocationID",
    "lag_1",
    "lag_2",
    "lag_24",
    "rolling_mean_24",
    "season",
    "trip_count")
    # Encode season column
    indexer = StringIndexer(
        inputCol="season",
        outputCol="season_index"
    )

    df = indexer.fit(df).transform(df)

    # Feature columns
    feature_cols = [
        "PULocationID",
        "lag_1",
        "lag_2",
        "lag_24",
        "rolling_mean_24",
        "season_index"
    ]

    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features"
    )

    df = assembler.transform(df)

    # Train / Test split
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    # Model
    rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="trip_count",
    numTrees=5,
    maxDepth=5)

    model = rf.fit(train_df)

    # Predictions
    predictions = model.transform(test_df)

    evaluator = RegressionEvaluator(
        labelCol="trip_count",
        predictionCol="prediction",
        metricName="rmse"
    )

    rmse = evaluator.evaluate(predictions)

    print("Model RMSE:", rmse)

    return model