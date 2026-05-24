# Data Science Projects Portfolio

A comprehensive collection of data science projects showcasing end-to-end machine learning workflows, from exploratory data analysis to model deployment.

## Repository Structure

```
data-science-projects/
├── sales-prediction/           # Retail sales forecasting project
│   ├── retail_sales_prediction.ipynb
│   ├── exploratory_data_analysis.ipynb
│   ├── data_preprocessing.ipynb
│   └── model_deployment.ipynb
│
├── health-analytics/           # Healthcare ML applications
│   ├── heart_disease_prediction.ipynb
│   └── income_classification.ipynb
│
├── datasets/                   # Training datasets
│   └── retail_sales_train.csv
│
└── models/                     # Trained models and artifacts
    ├── lgb_model_final.txt
    ├── label_encoders.pkl
    └── scaler.pkl
```

## Featured Projects

### 1. Retail Sales Prediction (Complete ML Pipeline)

**Objective**: Predict item sales across different retail outlets

**Dataset**: 8,500+ transactions with 12 features
- Item characteristics (weight, fat content, visibility, type, MRP)
- Outlet details (identifier, establishment year, size, location, type)
- Target: Item sales amount

**Workflow**:
1. **Exploratory Data Analysis** - Data exploration and visualization
2. **Data Preprocessing** - Missing value handling, encoding, scaling
3. **Model Training** - Multiple algorithm comparison
4. **Model Deployment** - Production-ready predictions

**Algorithms Compared**:
- XGBoost Regressor
- LightGBM (Best performer)
- Random Forest Regressor

**Key Features**:
- Complete preprocessing pipeline with scalers and encoders
- Feature importance analysis
- Model performance visualization
- Saved models ready for deployment
- Production inference examples

**Performance Metrics**:
- R2 Score, RMSE, MAE
- Actual vs Predicted scatter plots
- Feature importance rankings

---

### 2. Heart Disease Prediction

**Objective**: Predict heart disease presence based on medical indicators

**Dataset**: UCI Heart Disease dataset
- Clinical measurements
- Patient demographics
- Medical history

**Techniques**:
- Data fetching from UCI repository
- Classification modeling
- Medical data preprocessing
- Risk assessment

**Applications**:
- Early disease detection
- Risk factor identification
- Patient screening

---

### 3. Income Classification

**Objective**: Predict income level (>50K or <=50K) from census data

**Dataset**: UCI Adult dataset
- Demographics (age, education, occupation)
- Work information
- Family status

**Techniques**:
- Binary classification
- Feature engineering for census data
- Handling categorical variables
- Class imbalance treatment

**Applications**:
- Socioeconomic analysis
- Policy planning
- Resource allocation

## Technologies Used

**Core Libraries**:
- Python 3.x
- pandas - Data manipulation
- numpy - Numerical computing
- scikit-learn - Machine learning framework

**Algorithms**:
- XGBoost - Gradient boosting
- LightGBM - Fast gradient boosting
- Random Forest - Ensemble learning

**Preprocessing**:
- LabelEncoder - Categorical encoding
- MinMaxScaler - Feature normalization
- SimpleImputer - Missing value handling

**Visualization**:
- matplotlib - Plotting
- seaborn - Statistical graphics

## Installation

```bash
# Install required packages
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn

# For UCI datasets
pip install ucimlrepo
```

## Quick Start

### Sales Prediction Project

```bash
# 1. Navigate to project
cd sales-prediction/

# 2. Run notebooks in order
jupyter notebook retail_sales_prediction.ipynb
```

### Using Trained Models

```python
import pickle
import lightgbm as lgb

# Load the LightGBM model
model = lgb.Booster(model_file='models/lgb_model_final.txt')

# Load preprocessors
with open('models/label_encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Make predictions
predictions = model.predict(X_new)
```

## Project Highlights

### Sales Prediction Pipeline

**Data Preprocessing**:
- Missing value imputation (mean for numerical, mode for categorical)
- Label encoding for categorical features
- MinMax scaling for numerical features
- Train-test split (80-20)

**Feature Engineering**:
- Item characteristics analysis
- Outlet performance metrics
- Temporal features from establishment year

**Model Selection**:
```
Algorithm         R2 Score    RMSE     Training Time
---------------------------------------------------------
LightGBM          0.XXX       XXX      Fast
XGBoost           0.XXX       XXX      Medium  
Random Forest     0.XXX       XXX      Slow
```

**Deployment Ready**:
- Serialized models (LightGBM saved as .txt)
- Preprocessors saved (encoders, scaler)
- Inference pipeline included
- Performance benchmarks documented

### Health Analytics

**Heart Disease Prediction**:
- Binary classification problem
- Medical feature interpretation
- Clinical decision support

**Income Classification**:
- Multi-feature census analysis
- Socioeconomic pattern recognition
- Fair ML considerations

## Model Performance Visualization

Projects include:
- Actual vs Predicted scatter plots
- Feature importance bar charts
- Error distribution analysis
- Model comparison metrics

## Best Practices Demonstrated

1. **Complete ML Pipeline**: EDA, preprocessing, training, evaluation, deployment
2. **Model Comparison**: Multiple algorithms tested and compared
3. **Reproducibility**: Random seeds set, models saved
4. **Code Organization**: Modular notebooks for each stage
5. **Documentation**: Clear explanations and comments
6. **Production Ready**: Serialized models and preprocessors

## Dataset Information

### retail_sales_train.csv

**Size**: 8,523 records, 12 columns

**Features**:
- Item_Identifier: Product ID
- Item_Weight: Product weight
- Item_Fat_Content: Low Fat / Regular
- Item_Visibility: Display area percentage
- Item_Type: Category (Dairy, Soft Drinks, Meat, etc.)
- Item_MRP: Maximum Retail Price
- Outlet_Identifier: Store ID
- Outlet_Establishment_Year: Store opening year
- Outlet_Size: Small / Medium / High
- Outlet_Location_Type: Tier 1 / 2 / 3
- Outlet_Type: Grocery Store / Supermarket
- Item_Outlet_Sales: Target variable (sales amount)

## Key Learnings

- Gradient boosting (LightGBM, XGBoost) excels for tabular data
- Feature engineering improves model performance
- Proper preprocessing is critical for accuracy
- Model comparison reveals best algorithm for the task
- Visualization aids model interpretation

## Future Enhancements

- Deep learning models for comparison
- Automated hyperparameter tuning
- Cross-validation implementation
- Additional feature engineering
- Model ensembling techniques
- API deployment with Flask/FastAPI
- Docker containerization
- CI/CD pipeline integration

## Use Cases

**Retail Sales Prediction**:
- Inventory management
- Demand forecasting
- Revenue optimization
- Store performance analysis

**Health Analytics**:
- Medical screening
- Risk stratification
- Treatment planning
- Resource allocation

## Contributing

To extend these projects:
1. Add new algorithms for comparison
2. Implement advanced feature engineering
3. Create visualization dashboards
4. Deploy models as APIs
5. Add automated testing

## References

- XGBoost Documentation: https://xgboost.readthedocs.io/
- LightGBM Documentation: https://lightgbm.readthedocs.io/
- UCI ML Repository: https://archive.ics.uci.edu/ml/
- Scikit-learn: https://scikit-learn.org/

## License

This project is available for educational and portfolio purposes.

## Author

Data Science Portfolio Collection

---

Last updated: 2024
