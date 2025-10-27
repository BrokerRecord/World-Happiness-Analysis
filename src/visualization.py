import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pandas as pd
import numpy as np


class HappinessVisualizer:
    def __init__(self):
        self.set_style()

    def set_style(self):
        """Set consistent plotting style"""
        plt.style.use("seaborn-v0_8")
        sns.set_palette("husl")

    def plot_happiness_vs_gdp(self, df, year=None):
        """Plot happiness score vs GDP per capita - optionally for specific year"""
        if year:
            plot_df = df[df["year"] == year]
            title_suffix = f" ({year})"
        else:
            plot_df = df
            title_suffix = " (All Years)"

        plt.figure(figsize=(10, 6))

        # Use different colors for different years if plotting all years
        if year is None and "year" in df.columns:
            scatter = plt.scatter(
                plot_df["log_gdp_per_capita"],
                plot_df["life_ladder"],
                alpha=0.6,
                c=plot_df["year"],
                cmap="viridis",
            )
            plt.colorbar(scatter, label="Year")
        else:
            scatter = plt.scatter(
                plot_df["log_gdp_per_capita"],
                plot_df["life_ladder"],
                alpha=0.6,
                c=plot_df["life_ladder"],
                cmap="viridis",
            )
            plt.colorbar(scatter, label="Happiness Score")

        plt.xlabel("Log GDP per Capita")
        plt.ylabel("Happiness Score")
        plt.title(f"Happiness Score vs GDP per Capita{title_suffix}")
        plt.grid(True, alpha=0.3)

        # Add correlation coefficient
        correlation = plot_df["log_gdp_per_capita"].corr(plot_df["life_ladder"])
        plt.text(
            0.05,
            0.95,
            f"Correlation: {correlation:.3f}",
            transform=plt.gca().transAxes,
            bbox=dict(boxstyle="round", facecolor="white"),
        )

        return plt.gcf()

    def plot_happiness_vs_life_expectancy(self, df, year=None):
        """Plot happiness score vs life expectancy - optionally for specific year"""
        if year:
            plot_df = df[df["year"] == year]
            title_suffix = f" ({year})"
        else:
            plot_df = df
            title_suffix = " (All Years)"

        plt.figure(figsize=(10, 6))

        if year is None and "year" in df.columns:
            scatter = plt.scatter(
                plot_df["healthy_life_expectancy_at_birth"],
                plot_df["life_ladder"],
                alpha=0.6,
                c=plot_df["year"],
                cmap="plasma",
            )
            plt.colorbar(scatter, label="Year")
        else:
            scatter = plt.scatter(
                plot_df["healthy_life_expectancy_at_birth"],
                plot_df["life_ladder"],
                alpha=0.6,
                c=plot_df["life_ladder"],
                cmap="plasma",
            )
            plt.colorbar(scatter, label="Happiness Score")

        plt.xlabel("Healthy Life Expectancy at Birth")
        plt.ylabel("Happiness Score")
        plt.title(f"Happiness Score vs Life Expectancy{title_suffix}")
        plt.grid(True, alpha=0.3)

        # Add correlation coefficient
        correlation = plot_df["healthy_life_expectancy_at_birth"].corr(
            plot_df["life_ladder"]
        )
        plt.text(
            0.05,
            0.95,
            f"Correlation: {correlation:.3f}",
            transform=plt.gca().transAxes,
            bbox=dict(boxstyle="round", facecolor="white"),
        )

        return plt.gcf()

    def plot_world_map(self, df, year=None):
        """Create a world map of happiness scores for specific year or latest year"""
        if year is None:
            # Use the most recent year available
            year = df["year"].max()

        df_year = df[df["year"] == year]

        fig = px.choropleth(
            df_year,
            locations="country_name",
            locationmode="country names",
            color="life_ladder",
            hover_name="country_name",
            hover_data=["log_gdp_per_capita", "healthy_life_expectancy_at_birth"],
            color_continuous_scale="Viridis",
            title=f"World Happiness Scores ({year})",
            range_color=(df["life_ladder"].min(), df["life_ladder"].max()),
        )

        fig.update_layout(geo=dict(showframe=False, showcoastlines=True))
        return fig

    def plot_correlation_heatmap(self, df, year=None):
        """Plot correlation heatmap for specific year or all years"""
        if year:
            plot_df = df[df["year"] == year]
            title_suffix = f" ({year})"
        else:
            plot_df = df
            title_suffix = " (All Years)"

        # Select only numeric columns
        numeric_df = plot_df.select_dtypes(include=[np.number])

        plt.figure(figsize=(10, 8))
        correlation_matrix = numeric_df.corr()

        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(
            correlation_matrix,
            mask=mask,
            annot=True,
            cmap="coolwarm",
            center=0,
            square=True,
            linewidths=0.5,
            fmt=".2f",
        )
        plt.title(f"Correlation Matrix of Happiness Factors{title_suffix}")
        plt.tight_layout()

        return plt.gcf()

    def plot_temporal_trends(self, df, countries=None):
        """Plot happiness trends over time for specific countries"""
        if countries is None:
            # Select top 5 countries by average happiness
            avg_happiness = df.groupby("country_name")["life_ladder"].mean().nlargest(5)
            countries = avg_happiness.index.tolist()

        plt.figure(figsize=(12, 6))

        for country in countries:
            country_data = df[df["country_name"] == country]
            plt.plot(
                country_data["year"],
                country_data["life_ladder"],
                marker="o",
                label=country,
                linewidth=2,
            )

        plt.xlabel("Year")
        plt.ylabel("Happiness Score")
        plt.title("Happiness Trends Over Time")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        return plt.gcf()

    def plot_feature_relationships(self, df, year=None):
        """Create pairplot of key features for specific year or all years"""
        if year:
            plot_df = df[df["year"] == year]
        else:
            plot_df = df

        key_features = [
            "life_ladder",
            "log_gdp_per_capita",
            "healthy_life_expectancy_at_birth",
            "social_support",
        ]

        available_features = [feat for feat in key_features if feat in plot_df.columns]

        if len(available_features) >= 3:
            if year is None and "year" in plot_df.columns:
                # Color by year when showing all data
                g = sns.pairplot(
                    plot_df[available_features + ["year"]],
                    diag_kind="kde",
                    hue="year",
                    palette="viridis",
                )
            else:
                g = sns.pairplot(
                    plot_df[available_features],
                    diag_kind="kde",
                    plot_kws={"alpha": 0.6},
                )

            year_suffix = f" ({year})" if year else " (All Years)"
            g.fig.suptitle(f"Pairplot of Happiness Factors{year_suffix}", y=1.02)
            return g.fig
