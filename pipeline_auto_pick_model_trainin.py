import pandas as pd
import numpy as np
import time
import joblib

# Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor

# -----------------------------------
# 1. Load Dataset
# -----------------------------------
file_path = r"C:\Users\HP\Desktop\daily_post_github_aslinked\linked\ml_topics\l_inear_rg\houses.csv"
df = pd.read_csv(file_path)

# Remove extreme outliers
df = df[df['price'] < df['price'].quantile(0.99)]

# Log transform
df['price'] = np.log1p(df['price'])

features = [
    'sqft_living', 'grade', 'bathrooms', 'lat',
    'sqft_above', 'view', 'waterfront',
    'sqft_lot', 'bedrooms', 'condition'
]

X = df[features]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------
# 2. Preprocessing
# -----------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), features)
    ]
)

# -----------------------------------
# 3. Selected Efficient Models
# -----------------------------------
models = {
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    ),
    "SVR": SVR(),
    "Ridge": Ridge(alpha=1.0),
    "Linear Regression": LinearRegression(),
    "Lasso": Lasso(alpha=0.01),
    "ElasticNet": ElasticNet(alpha=0.01),
    "Decision Tree": DecisionTreeRegressor(max_depth=10),
    "AdaBoost": AdaBoostRegressor(n_estimators=200, random_state=42),
    "KNN": KNeighborsRegressor(n_neighbors=5),
}

results = []

# -----------------------------------
# 4. Train + Evaluate
# -----------------------------------
for name, model in models.items():

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    start = time.time()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    end = time.time()

    r2 = r2_score(y_test, predictions)
    train_time = end - start

    # Balanced scoring formula
    score = r2 - (0.005 * train_time)

    results.append((name, pipeline, r2, train_time, score))

# -----------------------------------
# 5. Auto Select Best Model
# -----------------------------------
results.sort(key=lambda x: x[4], reverse=True)

best_name, best_pipeline, best_r2, best_time, _ = results[0]

print("\n🏆 AUTO SELECTED PRODUCTION MODEL")
print(f"Model Name   : {best_name}")
print(f"R2 Score     : {best_r2:.4f}")
print(f"Training Time: {best_time:.4f} sec")

# -----------------------------------
# 6. Save for Deployment
# -----------------------------------
joblib.dump(best_pipeline, "production_model.pkl")

print("\n✅ production_model.pkl saved successfully")
