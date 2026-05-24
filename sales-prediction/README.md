# Retail Sales Prediction

End-to-end machine learning project for predicting retail item sales across different outlets.

## Project Overview

**Business Problem**: Predict sales for different products across various retail outlets to optimize inventory and revenue.

**Solution**: Machine learning regression models trained on historical sales data with store and product characteristics.

## Notebooks

### 1. exploratory_data_analysis.ipynb

**Purpose**: Understand the data distribution and relationships

**Steps**:
- Load and inspect the dataset
- Check data types and missing values
- Generate statistical summaries
- Visualize feature distributions
- Identify patterns and correlations

**Key Insights**:
- Dataset contains 8,523 transactions
- 12 features including item and outlet characteristics
- Missing values in Item_Weight and Outlet_Size
- Target variable: Item_Outlet_Sales

---

### 2. data_preprocessing.ipynb

**Purpose**: Clean and prepare data for modeling

**Steps**:
1. Handle missing values
   - Item_Weight: Fill with mean
   - Outlet_Size: Fill with mode
2. Encode categorical variables
   - LabelEncoder for all categorical features
3. Feature scaling
   - MinMaxScaler for numerical features (0-1 range)
4. Save preprocessors for deployment

**Output Files**:
- label_encoders.pkl
- scaler.pkl

---

### 3. retail_sales_prediction.ipynb

**Purpose**: Train and compare multiple regression models

**Algorithms Trained**:

**XGBoost Regressor**
```python
XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)
```

**LightGBM (Selected)**
```python
lgb.train(
    params={
        'objective': 'regression',
        'metric': 'rmse',
        'boosting': 'gbdt'
    },
    train_set=lgb_train,
    valid_sets=[lgb_test]
)
```

**Random Forest Regressor**
```python
RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
```

**Model Comparison**:
- Performance metrics: R2 score, RMSE, MAE
- Visualization: Actual vs Predicted scatter plots
- Feature importance analysis
- Best model: LightGBM (saved as lgb_model_final.txt)

**Visualizations**:
- Scatter plots for each model
- Feature importance chart (Top 10 features)
- Residual analysis

---

### 4. model_deployment.ipynb

**Purpose**: Demonstrate model inference on new data

**Steps**:
1. Define new item characteristics
2. Load saved preprocessors
3. Apply same transformations
4. Load trained LightGBM model
5. Generate predictions

**Example Prediction**:
```python
new_item = {
    'Item_Fat_Content': 'Low Fat',
    'Item_Type': 'Dairy',
    'Outlet_Identifier': 'OUT049',
    'Outlet_Size': 'Medium',
    'Outlet_Location_Type': 'Tier 1',
    'Outlet_Type': 'Supermarket Type1',
    # ... other features
}
# Preprocessing + Prediction
predicted_sales = model.predict(preprocessed_data)
```

## Dataset Details

**Source**: retail_sales_train.csv

**Size**: 8,523 rows, 12 columns

**Features**:

**Item Features**:
- Item_Identifier: Unique product ID
- Item_Weight: Product weight
- Item_Fat_Content: Low Fat / Regular
- Item_Visibility: Percentage of display area
- Item_Type: Product category
- Item_MRP: Maximum Retail Price

**Outlet Features**:
- Outlet_Identifier: Store ID
- Outlet_Establishment_Year: Year established
- Outlet_Size: Small / Medium / High
- Outlet_Location_Type: Tier 1 / Tier 2 / Tier 3
- Outlet_Type: Store format

**Target**:
- Item_Outlet_Sales: Sales amount (to predict)

## Feature Importance

Top predictive features (from LightGBM):
1. Item_MRP (Most important)
2. Outlet_Type
3. Item_Visibility
4. Outlet_Identifier
5. Item_Type

## Model Performance

**Metrics Used**:
- R2 Score: Proportion of variance explained
- RMSE: Root Mean Squared Error
- MAE: Mean Absolute Error

**Evaluation**:
- Train-test split: 80-20
- Scatter plots show prediction accuracy
- Feature importance reveals key drivers

## Preprocessing Pipeline

```python
# 1. Missing Value Imputation
df['Item_Weight'].fillna(mean)
df['Outlet_Size'].fillna(mode)

# 2. Label Encoding
encoder = LabelEncoder()
df['categorical_col'] = encoder.fit_transform(df['categorical_col'])

# 3. Feature Scaling
scaler = MinMaxScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# 4. Save for deployment
pickle.dump(encoders, file)
pickle.dump(scaler, file)
```

## Usage

### Training Pipeline

```bash
# Run notebooks in sequence
1. exploratory_data_analysis.ipynb    # Understand data
2. data_preprocessing.ipynb            # Clean data
3. retail_sales_prediction.ipynb       # Train models
4. model_deployment.ipynb              # Test inference
```

### Production Inference

```python
import lightgbm as lgb
import pickle

# Load artifacts
model = lgb.Booster(model_file='../models/lgb_model_final.txt')
with open('../models/label_encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)
with open('../models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Preprocess new data
# ... apply encoders and scaler ...

# Predict
sales_prediction = model.predict(X_new)
```

## Business Applications

**Inventory Optimization**:
- Predict demand for better stock levels
- Reduce overstock and stockouts

**Revenue Forecasting**:
- Estimate future sales
- Budget planning

**Store Performance**:
- Identify high-performing outlets
- Optimize product placement

**Pricing Strategy**:
- Understand MRP impact on sales
- Dynamic pricing decisions

## Technical Highlights

- Gradient boosting algorithms (XGBoost, LightGBM)
- Complete preprocessing automation
- Model persistence for deployment
- Reproducible workflow
- Feature engineering opportunities

## Files Generated

**Models**:
- lgb_model_final.txt (2.7 MB) - Trained LightGBM model

**Preprocessors**:
- label_encoders.pkl (1 KB) - Categorical encoders
- scaler.pkl (748 bytes) - Feature scaler

## Next Steps

- Hyperparameter tuning with GridSearchCV
- Cross-validation for robust evaluation
- Additional feature engineering
- Time-based validation split
- Model monitoring framework
- API deployment

## Dependencies

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
lightgbm>=3.3.0
matplotlib>=3.4.0
```

---

This project demonstrates a production-ready ML workflow from raw data to deployable model.
