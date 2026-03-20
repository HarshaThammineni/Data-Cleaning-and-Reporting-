import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Create reports folder
if not os.path.exists("reports"):
    os.makedirs("reports")

# ==============================
# LOAD DATA
# ==============================
def load_data(file_path):
    try:
        df = pd.read_csv(file_path)
        print("✅ Data loaded successfully!\n")
        return df
    except Exception as e:
        print("❌ Error:", e)
        return None

# ==============================
# CLEAN DATA
# ==============================
def clean_data(df):

    # Remove duplicates
    df = df.drop_duplicates()

    # Fill missing values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    # Standardize text
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.lower().str.strip()

    # Convert date columns
    for col in df.columns:
        if 'date' in col.lower():
            df[col] = pd.to_datetime(df[col], errors='coerce')

    return df

# ==============================
# GENERATE REPORTS
# ==============================
def generate_reports(df):

    # Save cleaned data
    df.to_csv("reports/cleaned_data.csv", index=False)

    # Summary report
    df.describe(include='all').to_csv("reports/summary_report.csv")

    # Correlation
    df.corr(numeric_only=True).to_csv("reports/correlation_matrix.csv")

    # Histograms
    for col in df.select_dtypes(include=np.number).columns:
        plt.figure()
        df[col].hist()
        plt.title(col)
        plt.savefig(f"reports/{col}_hist.png")
        plt.close()

    # Bar charts
    for col in df.select_dtypes(include='object').columns:
        plt.figure()
        df[col].value_counts().head(10).plot(kind='bar')
        plt.title(col)
        plt.savefig(f"reports/{col}_bar.png")
        plt.close()

    print("✅ Reports generated!\n")

# ==============================
# MAIN
# ==============================
def main():
    file_path = "index_2.csv"   # ✅ your file

    df = load_data(file_path)

    if df is None:
        return

    print("🔍 Raw Data:\n", df.head())

    df = clean_data(df)

    print("🔍 Cleaned Data:\n", df.head())

    generate_reports(df)

    print("🎉 DONE!")

# Run
if __name__ == "__main__":
    main()