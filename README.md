🏠 House Price Prediction System (ML + Auto Pipeline + Deployment)
📌 Project Overview
This project predicts house prices using multiple regression models and automatically selects the best model based on:
📊 R² Score (Accuracy)
⚡ Training Time (Speed)
🧠 Balanced Performance Metric
The final selected model is deployed using a Streamlit web application.

Dataset used: King County House Sales Dataset (USA)
Target variable: price (USD $)

🚀 Task 1: Manual Model Comparison
In this task, we manually trained and evaluated multiple regression models to compare their performance.
📊 Models Tested
Linear Regression
Ridge
Lasso
ElasticNet
Decision Tree
Random Forest
Gradient Boosting
AdaBoost
SVR
KNN
XGBoost
📈 Evaluation Metrics
R² Score
Training Time (seconds)
Example Output
Model                R2 Score   Time (sec)
---------------------------------------------
Gradient Boosting    0.8161      0.8134
Random Forest        0.8066      2.4982
XGBoost              0.7980      0.5534
AdaBoost             0.7839      0.9075
SVR                  0.7678      0.0537
KNN                  0.7305      0.0088
Lasso                0.7141      0.0032
ElasticNet           0.7134      0.0027
Ridge                0.7107      0.0031
Linear Regression    0.7105      0.0047
Decision Tree        0.6763      0.0115

📌 Observation

Gradient Boosting achieved the highest R².

XGBoost provided good accuracy with faster training.

Linear models were very fast but less accurate.

Decision Tree showed overfitting.

🚀 Task 2: Automatic Pipeline + Auto Model Selection

To improve production readiness, we implemented:

✅ Scikit-learn Pipeline
✅ ColumnTransformer for preprocessing
✅ Automatic model selection
✅ Speed + Accuracy balancing formula
✅ Single production-ready model export

🧠 Auto Model Selection Logic

Each model is evaluated using:

Final Score = R² - (Penalty × Training Time)


This ensures:

High accuracy

Fast training

Balanced performance

The best model is automatically saved as:

production_model.pkl

🏗️ ML Pipeline Architecture
Input Data
   ↓
Preprocessing (StandardScaler via ColumnTransformer)
   ↓
Model Training (Multiple Models)
   ↓
Performance Evaluation
   ↓
Auto Selection
   ↓
Save Best Model (production_model.pkl)

🎨 Streamlit Deployment

The selected production model is deployed using Streamlit.

The app:

Accepts user house details

Sends data as Pandas DataFrame

Applies pipeline preprocessing automatically

Predicts price

Converts log-transformed output back to USD

📂 Project Structure
house-price-project/
│
├── kc_house_data.csv
├── manual_model_comparison.py
├── auto_production_train.py
├── production_model.pkl
├── app.py
├── requirements.txt
└── README.md

⚙️ Installation

Create virtual environment:
python -m venv venv

Activate:
Windows:
venv\Scripts\activate


Install dependencies:

pip install -r requirements.txt

▶️ How To Run
🔹 Step 1: Manual Model Comparison
python manual_model_comparison.py

🔹 Step 2: Auto Model Training
python auto_production_train.py


This will generate:
production_model.pkl

🔹 Step 3: Run Streamlit App
streamlit run app.py

📊 Features Used

sqft_living
grade
bathrooms
lat
sqft_above
view
waterfront
sqft_lot
bedrooms
condition

🏆 Final Results

✔ Multiple regression models evaluated
✔ Automatic best model selection
✔ Production-ready pipeline
✔ Clean ML–UI separation
✔ Deployable Streamlit application

🧠 Key Learning Outcomes

Regression model comparison

Pipeline creation
ColumnTransformer usage
Speed vs Accuracy trade-off
Model serialization (joblib)
Production deployment with Streamlit

 streamlit run app.py
You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.0.168:8501