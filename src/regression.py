import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


class HappinessPredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.results = {}

    def prepare_features(self, df, target_col="life_ladder", include_year=True):
        """Prepare features for regression analysis with optional year feature"""
        # Select numeric features excluding the target and identifier columns
        exclude_cols = ["country_name", target_col]
        if not include_year:
            exclude_cols.append("year")

        feature_cols = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col not in exclude_cols
        ]

        X = df[feature_cols]
        y = df[target_col]

        print(f"Using features: {feature_cols}")
        print(f"Target: {target_col}")
        print(f"Dataset size: {X.shape}")

        return X, y, feature_cols

    def train_models(self, X, y, test_size=0.2, random_state=42):
        """Train multiple regression models"""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Scale features (excluding year if present)
        if "year" in X.columns:
            year_col = X_train["year"]
            X_train_no_year = X_train.drop("year", axis=1)
            X_test_no_year = X_test.drop("year", axis=1)

            X_train_scaled = self.scaler.fit_transform(X_train_no_year)
            X_test_scaled = self.scaler.transform(X_test_no_year)

            # Add year back
            X_train_scaled = np.column_stack([X_train_scaled, year_col.values])
            X_test_scaled = np.column_stack([X_test_scaled, X_test["year"].values])
        else:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

        # Define models
        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Lasso Regression": Lasso(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        }

        # Train and evaluate models
        for name, model in models.items():
            if name == "Random Forest":
                # Random Forest doesn't typically require scaling
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            else:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)

            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            self.results[name] = {
                "model": model,
                "predictions": y_pred,
                "actual": y_test,
                "mse": mse,
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
                "feature_names": X.columns.tolist(),
            }

            print(f"{name}:")
            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE: {mae:.4f}")
            print(f"  R²: {r2:.4f}")
            print()

        return X_test, y_test

    def train_by_year(self, df, target_col="life_ladder"):
        """Train separate models for each year"""
        yearly_results = {}

        for year in sorted(df["year"].unique()):
            print(f"\n=== Training models for {year} ===")
            year_data = df[df["year"] == year]

            X, y, feature_cols = self.prepare_features(
                year_data, target_col, include_year=False
            )

            if len(X) < 10:  # Skip years with too few data points
                print(f"Skipping {year} - insufficient data")
                continue

            # Use a smaller test size for years with limited data
            test_size = min(0.3, 5 / len(X))  # Ensure at least 5 test samples

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

            # Train Random Forest (works well with small datasets)
            model = RandomForestRegressor(n_estimators=50, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            yearly_results[year] = {
                "model": model,
                "r2": r2,
                "rmse": rmse,
                "feature_importance": dict(
                    zip(feature_cols, model.feature_importances_)
                ),
            }

            print(f"R²: {r2:.3f}, RMSE: {rmse:.3f}")

        return yearly_results

    def plot_feature_importance(self, model_name="Random Forest"):
        """Plot feature importance for tree-based models"""
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return

        model = self.results[model_name]["model"]
        feature_names = self.results[model_name]["feature_names"]

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]

            plt.figure(figsize=(10, 6))
            plt.title(f"Feature Importance - {model_name}")
            plt.bar(range(len(importances)), importances[indices])
            plt.xticks(
                range(len(importances)),
                [feature_names[i] for i in indices],
                rotation=45,
            )
            plt.tight_layout()
            return plt.gcf()

    def plot_predictions_vs_actual(self):
        """Plot predicted vs actual values for all models"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()

        for idx, (name, result) in enumerate(self.results.items()):
            if idx < 4:  # Ensure we don't exceed subplot count
                axes[idx].scatter(
                    result.get("actual", []), result["predictions"], alpha=0.6
                )
                axes[idx].plot(
                    [result.get("actual", []).min(), result.get("actual", []).max()],
                    [result.get("actual", []).min(), result.get("actual", []).max()],
                    "r--",
                    lw=2,
                )
                axes[idx].set_xlabel("Actual Values")
                axes[idx].set_ylabel("Predicted Values")
                axes[idx].set_title(f'{name}\nR² = {result["r2"]:.3f}')

        plt.tight_layout()
        return fig

    def get_best_model(self):
        """Return the best performing model based on R² score"""
        if not self.results:
            return None

        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]["r2"])
        return best_model_name, self.results[best_model_name]
