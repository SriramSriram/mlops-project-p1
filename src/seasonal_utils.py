from pyspark.sql import DataFrame


def build_seasonal_datasets(monthly_dfs: dict):

    winter = monthly_dfs["df_1"].unionByName(monthly_dfs["df_2"]).unionByName(monthly_dfs["df_12"])
    spring = monthly_dfs["df_3"].unionByName(monthly_dfs["df_4"]).unionByName(monthly_dfs["df_5"])
    summer = monthly_dfs["df_6"].unionByName(monthly_dfs["df_7"]).unionByName(monthly_dfs["df_8"])
    fall = monthly_dfs["df_9"].unionByName(monthly_dfs["df_10"]).unionByName(monthly_dfs["df_11"])

    seasonal_dfs = {
        "Winter": winter,
        "Spring": spring,
        "Summer": summer,
        "Fall": fall
    }

    return seasonal_dfs