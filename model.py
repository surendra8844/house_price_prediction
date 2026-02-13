import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

# Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

# -----------------------------------
# 1. Load Dataset
# -----------------------------------
file_path = r"C:\Users\HP\Desktop\daily_post_github_aslinked\linked\ml_topics\l_inear_rg\houses.csv"
df = pd.read_csv(file_path)

# Remove outliers
df = df[df['price'] < df['price'].quantile(0.99)]

# Log transform target
df['price'] = np.log1p(df['price'])

# -----------------------------------
# 2. Feature Selection
# -----------------------------------
features = [
    'sqft_living', 'grade', 'bathrooms', 'lat',
    'sqft_above', 'view', 'waterfront',
    'sqft_lot', 'bedrooms', 'condition'
]

X = df[features]
y = df['price']

# -----------------------------------
# 3. Train-Test Split
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------
# 4. Scaling
# -----------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------
# 5. Models Dictionary
# -----------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.01),
    "ElasticNet": ElasticNet(alpha=0.01),
    "Decision Tree": DecisionTreeRegressor(max_depth=10),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, random_state=42),
    "AdaBoost": AdaBoostRegressor(n_estimators=200, random_state=42),
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "SVR": SVR(),
    "XGBoost": XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
}

# -----------------------------------
# 6. Train + Measure Time
# -----------------------------------
results = []

for name, model in models.items():

    start_time = time.time()

    # Scaled models
    if name in ["Linear Regression", "Ridge", "Lasso", "ElasticNet", "KNN", "SVR"]:
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    end_time = time.time()

    r2 = r2_score(y_test, predictions)
    training_time = end_time - start_time

    results.append((name, r2, training_time))

# -----------------------------------
# 7. Sort by R2
# -----------------------------------
results = sorted(results, key=lambda x: x[1], reverse=True)

# -----------------------------------
# 8. Print Results
# -----------------------------------
print("\n🏆 Model Performance Comparison\n")
print(f"{'Model':20s} {'R2 Score':10s} {'Time (sec)':10s}")
print("-" * 45)

for name, r2, t in results:
    print(f"{name:20s} {r2:.4f}      {t:.4f}")
