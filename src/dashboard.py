
from pathlib import Path
import pandas as pd


def load_dashboard_data():
    """
    Load the feature-engineered startup funding dataset.
    """

    project_dir = Path(__file__).resolve().parent.parent

    data_path = (
        project_dir
        / "data"
        / "processed"
        / "startup_funding_feature_engineered.csv"
    )

    df = pd.read_csv(data_path)

    return df


def get_dashboard_summary(df):
    """
    Calculate basic summary information for the dashboard.
    """

    summary = {
        "total_records": len(df),
        "total_cities": df["City_Grouped"].nunique(),
        "total_industries": df.loc[
    df["Industry_Grouped"] != "Unknown",
    "Industry_Grouped"
].nunique(),
        "total_investors": df["Investors Name"].nunique()
    }

    return summary
