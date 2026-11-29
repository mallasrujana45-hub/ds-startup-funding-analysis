
import pandas as pd
from pathlib import Path


def preprocess_data():

    # Find the main project folder
    project_folder = Path(__file__).resolve().parent.parent

    # Load the original dataset
    input_path = project_folder / "data" / "raw" / "startup_funding.csv"
    df = pd.read_csv(input_path)

    print("Original dataset shape:", df.shape)

    # --------------------------------------------------
    # 1. DATE CLEANING
    # --------------------------------------------------

    df["Date_Cleaned"] = (
        df["Date dd/mm/yyyy"]
        .astype("string")
        .str.replace("\u00a0", "", regex=False)
        .str.strip()
        .str.replace(".", "/", regex=False)
        .str.replace(r"/{2,}", "/", regex=True)
    )

    # Correct invalid date entries from the original notebook
    df.loc[192, "Date_Cleaned"] = "05/07/2018"
    df.loc[2571, "Date_Cleaned"] = "01/07/2015"

    df["Date_Cleaned"] = pd.to_datetime(
        df["Date_Cleaned"],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    df.loc[df["Sr No"] == 2606, "Date_Cleaned"] = pd.to_datetime(
        "10/07/2015",
        format="%d/%m/%Y"
    )

    df.loc[df["Sr No"] == 2607, "Date_Cleaned"] = pd.to_datetime(
        "10/07/2015",
        format="%d/%m/%Y"
    )

    print("Remaining invalid dates:",
          df["Date_Cleaned"].isnull().sum())

    # --------------------------------------------------
    # 2. FUNDING AMOUNT CLEANING
    # --------------------------------------------------

    amount_text = df["Amount in USD"].astype("string")
    amount_text = amount_text.str.replace(
        "\u00a0", "", regex=False
    )
    amount_text = amount_text.str.strip()

    df["Amount_Approximate"] = amount_text.str.endswith(
        "+", na=False
    )

    amount_text = amount_text.str.replace(
        ",", "", regex=False
    )
    amount_text = amount_text.str.replace(
        "+", "", regex=False
    )

    df["Amount_Cleaned"] = pd.to_numeric(
        amount_text, errors="coerce"
    )

    print("Funding amount cleaning completed!")

    # --------------------------------------------------
    # 3. CITY NAME CLEANING
    # --------------------------------------------------

    df["City_Cleaned"] = (
        df["City  Location"].astype("string")
    )

    df["City_Cleaned"] = (
        df["City_Cleaned"]
        .str.replace("\u00a0", " ", regex=False)
        .str.replace(r"\\xc2\\xa0", " ", regex=True)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.replace("\\\\xc2\\\\xa0", "", regex=False)
        .str.strip()
    )

    city_mapping = {
        "Bangalore": "Bengaluru",
        "Gurgaon": "Gurugram",
        "Ahemadabad": "Ahmedabad",
        "Kormangala": "Koramangala",
        "Ahemdabad": "Ahmedabad",
        "Bhubneswar": "Bhubaneswar",
        "Kolkatta": "Kolkata",
        "Nw Delhi": "New Delhi"
    }

    df["City_Cleaned"] = df["City_Cleaned"].replace(
        city_mapping
    )

    df["City_Cleaned"] = (
        df["City_Cleaned"]
        .str.replace(r",+$", "", regex=True)
        .str.strip()
    )

    print("City name cleaning completed!")

    # --------------------------------------------------
    # 4. INDUSTRY CLEANING
    # --------------------------------------------------

    df["Industry_Cleaned"] = (
        df["Industry Vertical"]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )

    industry_mapping = {
        "E-Commerce": "Ecommerce",
        "Fin-Tech": "Fintech",
        "Ed-Tech": "EdTech",
        "Edtech": "EdTech",
        "Food And Beverage": "Food & Beverage",
        "Food & Beverages": "Food & Beverage",
        "Information Technology": "IT",
        "Saas": "SaaS",
        "It": "IT",
        "Food And Beverages": "Food & Beverage",
        "Fmcg": "FMCG"
    }

    df["Industry_Cleaned"] = (
        df["Industry_Cleaned"].replace(industry_mapping)
    )

    print("Industry cleaning completed!")

    # --------------------------------------------------
    # 5. SUB-VERTICAL CLEANING
    # --------------------------------------------------

    df["SubVertical_Cleaned"] = (
        df["SubVertical"]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )

    df["SubVertical_Cleaned"] = (
        df["SubVertical_Cleaned"].replace({
            "Saas": "SaaS"
        })
    )

    print("Sub-vertical cleaning completed!")

    # --------------------------------------------------
    # 6. INVESTMENT TYPE CLEANING
    # --------------------------------------------------

    df["Investment_Type_Cleaned"] = (
        df["InvestmentnType"]
        .astype("string")
        .str.strip()
        .str.replace(r"\\n", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    investment_mapping = {
        "Seed/ Angel Funding": "Seed/Angel Funding",
        "Seed / Angel Funding": "Seed/Angel Funding",
        "Angel / Seed Funding": "Seed/Angel Funding",
        "Seed / Angle Funding": "Seed/Angel Funding",
        "Seed /Angel Funding": "Seed/Angel Funding",
        "Private Equity Round": "Private Equity",
        "PrivateEquity": "Private Equity",
        "Debt-Funding": "Debt Funding",
        "Pre-Series A": "Pre-Series A",
        "pre-Series A": "Pre-Series A",
        "pre-series A": "Pre-Series A",
        "Pre-series A": "Pre-Series A",
        "Pre Series A": "Pre-Series A",
        "Seed Funding Round": "Seed Funding",
        "Seed funding": "Seed Funding",
        "Crowd funding": "Crowd Funding"
    }

    df["Investment_Type_Cleaned"] = (
        df["Investment_Type_Cleaned"].replace(
            investment_mapping
        )
    )

    df["Investment_Type_Cleaned"] = (
        df["Investment_Type_Cleaned"]
        .str.replace("\\", "", regex=False)
        .str.strip()
    )

    print("Investment type cleaning completed!")

    # --------------------------------------------------
    # 7. INVESTOR NAME CLEANING
    # --------------------------------------------------

    df["Investors_Cleaned"] = (
        df["Investors Name"]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    investor_mapping = {
        "Undisclosed investors": "Undisclosed Investors",
        "undisclosed investors": "Undisclosed Investors",
        "Undisclosed investor": "Undisclosed Investors",
        "Undisclosed": "Undisclosed Investors",
        "Undisclosed Investor": "Undisclosed Investors"
    }

    df["Investors_Cleaned"] = (
        df["Investors_Cleaned"].replace(investor_mapping)
    )

    print("Investor name cleaning completed!")

    # --------------------------------------------------
    # 8. REMARKS CLEANING
    # --------------------------------------------------

    df["Remarks_Cleaned"] = (
        df["Remarks"]
        .astype("string")
        .str.replace(r"\\xc2\\xa0", "", regex=True)
        .str.replace(r"\\n", " ", regex=True)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.replace("\\\\xc2\\\\xa0", "", regex=False)
        .str.replace("\\\\n", " ", regex=False)
        .str.replace("\\", "", regex=False)
        .str.strip()
    )

    print("Remarks cleaning completed!")

    # --------------------------------------------------
    # 9. HANDLE MISSING CATEGORICAL VALUES
    # --------------------------------------------------

    categorical_columns = [
        "City_Cleaned",
        "Industry_Cleaned",
        "SubVertical_Cleaned",
        "Investment_Type_Cleaned",
        "Investors_Cleaned"
    ]

    for col in categorical_columns:
        df[col] = df[col].fillna("Unknown")

    print("Categorical missing values handled!")

    # --------------------------------------------------
    # 10. OUTLIER IDENTIFICATION USING IQR
    # --------------------------------------------------

    Q1 = df["Amount_Cleaned"].quantile(0.25)
    Q3 = df["Amount_Cleaned"].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df["Is_Outlier"] = (
        df["Amount_Cleaned"] > upper_limit
    )

    print("Number of outliers:", df["Is_Outlier"].sum())

    # --------------------------------------------------
    # 11. SAVE PROCESSED DATASET
    # --------------------------------------------------

    output_folder = project_folder / "data" / "processed"
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / "startup_funding_cleaned_from_src.csv"

    df.to_csv(output_path, index=False)

    print("Final dataset shape:", df.shape)
    print("Cleaned dataset saved at:", output_path)

    return df


if __name__ == "__main__":
    preprocess_data()
