from scipy.stats import ks_2samp
from src.drift_metrics import calculate_psi, compute_wasserstein


def run_drift_tests(df1, df2, column="trip_count"):

    data1 = [r[column] for r in df1.select(column).collect()]
    data2 = [r[column] for r in df2.select(column).collect()]

    # KS Test
    ks_stat, p_value = ks_2samp(data1, data2)

    # PSI
    psi_value = calculate_psi(data1, data2)

    # Wasserstein
    wasserstein = compute_wasserstein(data1, data2)

    # Drift decision
    drift_flag = "Drift" if p_value < 0.05 or psi_value > 0.2 else "No Drift"

    return {
        "KS_Statistic": ks_stat,
        "p_value": p_value,
        "PSI": psi_value,
        "Wasserstein": wasserstein,
        "Drift": drift_flag
    }