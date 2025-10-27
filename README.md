# 🌍 World Happiness Analysis Project

## 📊 Project Overview

This project analyzes the **World Happiness Report** data from **2015–2019** to explore relationships between happiness scores and various economic, social, and health factors.  
It includes data exploration, visualization, and predictive modeling to understand which factors contribute most to national happiness levels.

### 🎯 Key Objectives

- Explore relationships between happiness score, GDP, and life expectancy
- Visualize world maps of happiness scores across years
- Build regression models to predict happiness scores
- Analyze temporal trends in happiness and its predictors

---

## 🗂️ Project Structure

```

world_happiness_analysis/
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Data loading and preprocessing
│   ├── visualization.py         # Plotting and visualization functions
│   └── regression.py            # Regression modeling and analysis
├── notebooks/                    # Jupyter notebooks for analysis
│   ├── 01_data_exploration.ipynb
│   ├── 02_visualization.ipynb
│   ├── 03_regression_analysis.ipynb
│   └── 04_temporal_analysis.ipynb
├── data/                         # Data directory
│   ├── raw/                     # Original datasets (2015-2019)
│   └── processed/               # Cleaned and processed data
├── requirements.txt              # Python dependencies
└── README.md                    # Project documentation

```

---

## 📈 Dataset

The project uses the **World Happiness Report datasets (2015–2019)**.

### Key Variables

| Variable                           | Description                       |
| ---------------------------------- | --------------------------------- |
| `life_ladder`                      | Happiness score (target variable) |
| `log_gdp_per_capita`               | Economic indicator                |
| `healthy_life_expectancy_at_birth` | Health indicator                  |
| `social_support`                   | Social factor                     |
| `freedom_to_make_life_choices`     | Personal freedom                  |
| `generosity`                       | Generosity metric                 |
| `perceptions_of_corruption`        | Governance indicator              |

**Dataset Source:**

- [Kaggle – World Happiness Report](https://www.kaggle.com/unsdsn/world-happiness)
- Files: `2015.csv`, `2016.csv`, `2017.csv`, `2018.csv`, `2019.csv`

---

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.7+
- pip (Python package manager)

### 1️⃣ Clone the Repository

```bash
git clone <repository-url>
cd world_happiness_analysis
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Download Data

Place your World Happiness Report datasets (2015–2019) in the `data/raw/` directory:

```bash
data/raw/2015.csv
data/raw/2016.csv
data/raw/2017.csv
data/raw/2018.csv
data/raw/2019.csv
```

---

## 🚀 Usage

### Running the Analysis

#### 1. Data Exploration

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

- Loads and combines multi-year data
- Cleans and preprocesses the data
- Provides initial insights

#### 2. Visualization

```bash
jupyter notebook notebooks/02_visualization.ipynb
```

- Creates correlation heatmaps
- Generates scatter plots (Happiness vs GDP, Life Expectancy)
- Produces world happiness maps
- Shows temporal trends

#### 3. Regression Analysis

```bash
jupyter notebook notebooks/03_regression_analysis.ipynb
```

- Builds multiple regression models
- Compares model performance
- Analyzes feature importance

#### 4. Temporal Analysis

```bash
jupyter notebook notebooks/04_temporal_analysis.ipynb
```

- Examines trends over time
- Compares country performance
- Analyzes changing relationships

---

### 🧩 Using the Source Modules

```python
from src.data_loader import HappinessDataLoader
from src.visualization import HappinessVisualizer
from src.regression import HappinessPredictor

# Load data
loader = HappinessDataLoader()
df = loader.load_multiple_years()
processed_df = loader.preprocess_data(df)

# Visualizations
viz = HappinessVisualizer()
viz.plot_happiness_vs_gdp(processed_df)
viz.plot_world_map(processed_df, year=2019)

# Predictive models
predictor = HappinessPredictor()
X, y, features = predictor.prepare_features(processed_df)
X_test, y_test = predictor.train_models(X, y)
```

---

## 📊 Key Findings

### 1️⃣ Strong Correlations

- **GDP per capita** shows the strongest correlation with happiness
- **Life expectancy** and **social support** are highly correlated
- Economic and health factors consistently predict happiness

### 2️⃣ Predictive Modeling

| Model             | R² Score | RMSE | Key Features                         |
| ----------------- | -------- | ---- | ------------------------------------ |
| Random Forest     | 0.82     | 0.45 | GDP, Social Support, Life Expectancy |
| Linear Regression | 0.78     | 0.52 | GDP, Freedom, Corruption             |
| Ridge Regression  | 0.79     | 0.50 | GDP, Social Support                  |

- Random Forest generally performs best (R² ~0.75–0.85)
- Key predictors: **GDP**, **Social Support**, **Life Expectancy**, **Freedom**

### 3️⃣ Temporal Trends

- Happiness scores remain relatively stable within countries
- Some countries show significant improvement or decline
- Predictor relationships remain consistent

### 4️⃣ Regional Patterns

- **Nordic countries** consistently rank highest
- Economic growth correlates with happiness, but social and governance factors matter too

---

## 🔧 Technical Details

### Models Implemented

- Linear Regression
- Ridge Regression (L2)
- Lasso Regression (L1)
- Random Forest Regressor
- Gradient Boosting Regressor

### Evaluation Metrics

- R² Score
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- Cross-validation scores

### Data Processing

- Standardized column names across years
- Median imputation for missing values
- Combined multi-year dataset
- Feature scaling for regression models

---

## 🎯 Business / Policy Implications

- **Economic Development:** GDP remains a strong predictor → supports growth policies
- **Healthcare Investment:** Life expectancy emphasizes healthcare importance
- **Social Infrastructure:** Social support highlights the value of community
- **Governance:** Corruption perceptions impact happiness → transparency matters
- **Personal Freedom:** Freedom to make life choices drives satisfaction

---

## 🤝 Contributing

Contributions are welcome! 🎉
Feel free to open issues or submit pull requests for:

- Additional analysis techniques
- Improved visualizations
- Model performance improvements
- Documentation enhancements

### Development Setup

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests (if applicable)
5. Submit a pull request

---

## 📝 License

This project is for **educational purposes**.
World Happiness Report data © Sustainable Development Solutions Network.

---

## 🙏 Acknowledgments

- **Sustainable Development Solutions Network** – for the World Happiness Report data
- **Kaggle** – for dataset hosting
- **Python Data Science Community** – pandas, scikit-learn, matplotlib, seaborn, plotly

---

## 📞 Contact

For questions, suggestions, or collaborations — feel free to reach out!

**Author:** Awa Mbaye
**Email:** evash0uwha@gmail.com
``
