import pandas as pd
import numpy as np
import os
from glob import glob
import re


class HappinessDataLoader:
    def __init__(self):
        self.raw_data_path = "../data/raw/"
        self.processed_data_path = "../data/processed/"

    # ------------------------
    # LOAD MULTIPLE YEARS
    # ------------------------
    def load_multiple_years(self):
        """Load and combine multiple years of happiness data"""
        data_files = (
            glob(os.path.join(self.raw_data_path, "*.csv"))
            + glob(os.path.join(self.raw_data_path, "*.xls"))
            + glob(os.path.join(self.raw_data_path, "*.xlsx"))
        )

        if not data_files:
            print("❌ No data files found in data/raw/. Please add the datasets.")
            return None

        all_data = []
        for file_path in sorted(data_files):
            try:
                year = self._extract_year(file_path)
                df = self._load_file(file_path)
                df = self._standardize_columns(df)

                # Add or correct year
                if "year" not in df.columns:
                    df["year"] = year
                else:
                    df["year"] = (
                        pd.to_numeric(df["year"], errors="coerce")
                        .fillna(year)
                        .astype(int)
                    )

                # Drop rows with no country name
                if "country_name" in df.columns:
                    df = df.dropna(subset=["country_name"])
                elif "country" in df.columns:
                    df = df.dropna(subset=["country"])

                print(
                    f"✅ Loaded {os.path.basename(file_path)} ({len(df)} rows, year={year})"
                )
                all_data.append(df)

            except Exception as e:
                print(f"⚠️ Error loading {file_path}: {e}")

        if not all_data:
            print("❌ No valid data loaded.")
            return None

        combined_df = pd.concat(all_data, ignore_index=True)
        combined_df["year"] = combined_df["year"].astype(int)
        print(f"\n✅ Combined dataset shape: {combined_df.shape}")
        print(f"📅 Years present: {sorted(combined_df['year'].unique())}")
        return combined_df

    def _load_file(self, file_path):
        """Load CSV or Excel with fallback encoding"""
        try:
            if file_path.endswith((".xls", ".xlsx")):
                return pd.read_excel(file_path)
            return pd.read_csv(file_path, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(file_path, encoding="latin1")

    def _extract_year(self, file_path):
        """Extract year from filename"""
        filename = os.path.basename(file_path)
        year_match = re.search(r"(20[0-9]{2})", filename)
        if year_match:
            return int(year_match.group(1))
        print(f"⚠️ Warning: Could not extract year from {filename}, defaulting to 2023")
        return 2023

    # ------------------------
    # STANDARDIZE COLUMN NAMES
    # ------------------------
    def _standardize_columns(self, df):
        df = df.copy()
        df.columns = (
            df.columns.str.strip()
            .str.lower()
            .str.replace(" ", "_")
            .str.replace("-", "_")
            .str.replace("(", "")
            .str.replace(")", "")
        )

        mapping = {
            # Core
            "country": "country_name",
            "country_or_region": "country_name",
            "happiness_score": "life_ladder",
            "score": "life_ladder",
            "ladder_score": "life_ladder",
            "rank": "happiness_rank",
            "overall_rank": "happiness_rank",
            "happiness_rank": "happiness_rank",
            # GDP / economy
            "economy_gdp_per_capita": "log_gdp_per_capita",
            "gdp_per_capita": "log_gdp_per_capita",
            "economy": "log_gdp_per_capita",
            "logged_gdp_per_capita": "log_gdp_per_capita",
            # Health
            "health_life_expectancy": "healthy_life_expectancy_at_birth",
            "life_expectancy": "healthy_life_expectancy_at_birth",
            "health": "healthy_life_expectancy_at_birth",
            # Social
            "family": "social_support",
            "social_support": "social_support",
            # Freedom
            "freedom": "freedom_to_make_life_choices",
            "freedom_to_make_life_choices": "freedom_to_make_life_choices",
            # Corruption
            "trust_government_corruption": "perceptions_of_corruption",
            "corruption": "perceptions_of_corruption",
            "perceptions_of_corruption": "perceptions_of_corruption",
            "trust": "perceptions_of_corruption",
            # Others
            "generosity": "generosity",
            "dystopia_residual": "dystopia_residual",
            "standard_error": "standard_error",
            "region": "region",
        }

        df.rename(
            columns={k: v for k, v in mapping.items() if k in df.columns}, inplace=True
        )
        return df

    # ------------------------
    # PREPROCESS DATA
    # ------------------------
    def preprocess_data(self, df):
        """Clean and preprocess the combined happiness data"""
        processed = df.copy()
        processed = processed.drop_duplicates(
            subset=["country_name", "year"], keep="first"
        )

        # Keep main columns
        main_cols = [
            "country_name",
            "year",
            "life_ladder",
            "happiness_rank",
            "log_gdp_per_capita",
            "healthy_life_expectancy_at_birth",
            "social_support",
            "freedom_to_make_life_choices",
            "generosity",
            "perceptions_of_corruption",
            "dystopia_residual",
        ]
        existing = [c for c in main_cols if c in processed.columns]
        processed = processed[existing]

        # Convert numeric columns
        for col in processed.select_dtypes(include=["object"]).columns:
            if col not in ["country_name", "region"]:
                processed[col] = pd.to_numeric(processed[col], errors="coerce")

        # Fill missing numeric values
        for col in processed.select_dtypes(include=[np.number]).columns:
            if processed[col].isnull().any():
                # Median per year first
                processed[col] = processed.groupby("year")[col].transform(
                    lambda x: x.fillna(x.median())
                )
                # Then overall median
                processed[col] = processed[col].fillna(processed[col].median())

        # Drop rows missing country/year
        processed = processed.dropna(subset=["country_name", "year"])
        processed["year"] = processed["year"].astype(int)

        print("\n✅ Final Preprocessing Summary:")
        print(f"Shape: {processed.shape}")
        print(f"Years: {sorted(processed['year'].unique())}")
        print(f"Countries: {processed['country_name'].nunique()}")
        print(f"Columns: {list(processed.columns)}")

        return processed

    # ------------------------
    # ANALYZE TEMPORAL TRENDS
    # ------------------------
    def analyze_temporal_trends(self, df):
        if "year" not in df.columns:
            print("⚠️ No year column available.")
            return None

        yearly = (
            df.groupby("year")
            .agg(
                {
                    "life_ladder": ["mean", "median", "std"],
                    "log_gdp_per_capita": "mean",
                    "healthy_life_expectancy_at_birth": "mean",
                    "freedom_to_make_life_choices": "mean",
                }
            )
            .round(3)
        )

        print("\n📈 Yearly Statistics:")
        print(yearly)
        return yearly

    # ------------------------
    # SAVE PROCESSED DATA
    # ------------------------
    def save_processed_data(self, df, filename="happiness_processed.csv"):
        os.makedirs(self.processed_data_path, exist_ok=True)
        path = os.path.join(self.processed_data_path, filename)
        df.to_csv(path, index=False)
        print(f"💾 Processed data saved to {path}")
