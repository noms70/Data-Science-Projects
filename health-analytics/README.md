# Health Analytics Projects

Machine learning applications for healthcare and socioeconomic analysis using UCI datasets.

## Projects

### 1. Heart Disease Prediction

**Objective**: Predict the presence of heart disease based on medical test results and patient characteristics.

**Dataset**: UCI Heart Disease Dataset
- Source: UCI Machine Learning Repository
- Features: Clinical measurements and patient demographics
- Target: Presence/absence of heart disease

**Medical Features**:
- Age
- Sex
- Chest pain type
- Resting blood pressure
- Serum cholesterol
- Fasting blood sugar
- Resting ECG results
- Maximum heart rate achieved
- Exercise-induced angina
- ST depression
- Slope of peak exercise ST segment
- Number of major vessels
- Thalassemia type

**Workflow**:
1. Fetch dataset from UCI repository using ucimlrepo
2. Exploratory data analysis
3. Data preprocessing
4. Feature selection
5. Model training and evaluation
6. Clinical interpretation

**Applications**:
- Early disease detection
- Risk assessment
- Patient screening
- Treatment planning
- Resource allocation

**Clinical Relevance**:
- Non-invasive risk prediction
- Identifies high-risk patients
- Supports medical decision-making
- Reduces unnecessary testing

---

### 2. Income Classification

**Objective**: Predict whether a person earns more than 50K per year based on census data.

**Dataset**: UCI Adult Dataset (Census Income)
- Source: UCI Machine Learning Repository
- Features: Demographic and employment information
- Target: Income level (>50K or <=50K)
- Also known as "Adult" or "Census Income" dataset

**Features**:
- Age
- Workclass (employment type)
- Education level
- Marital status
- Occupation
- Relationship
- Race
- Sex
- Capital gain/loss
- Hours per week worked
- Native country

**Workflow**:
1. Load dataset from UCI repository
2. Handle missing values (marked as '?')
3. Encode categorical variables
4. Feature engineering
5. Address class imbalance
6. Train classification models
7. Evaluate fairness and bias

**Applications**:
- Socioeconomic analysis
- Policy planning
- Resource allocation
- Education program targeting
- Workforce development

**Ethical Considerations**:
- Fair ML practices
- Bias detection and mitigation
- Privacy-preserving analysis
- Responsible use of demographic data

## Technical Details

### Heart Disease Prediction

**Data Loading**:
```python
from ucimlrepo import fetch_ucirepo

# Fetch dataset
heart_disease = fetch_ucirepo(id=45)

# Data
X = heart_disease.data.features
y = heart_disease.data.targets
```

**Preprocessing Steps**:
- Handle missing values
- Normalize continuous features
- Encode categorical variables
- Feature correlation analysis
- Train-test split

**Model Options**:
- Logistic Regression (baseline)
- Random Forest
- Gradient Boosting
- Neural Networks

**Evaluation Metrics**:
- Accuracy
- Precision (critical for medical applications)
- Recall (minimize false negatives)
- F1-Score
- ROC-AUC
- Confusion matrix

---

### Income Classification

**Data Loading**:
```python
from ucimlrepo import fetch_ucirepo

# Fetch dataset
adult = fetch_ucirepo(id=2)

# Data
X = adult.data.features
y = adult.data.targets
```

**Preprocessing Steps**:
- Handle missing values ('?' replacement)
- One-hot encode categorical features
- Feature scaling for numerical features
- Handle class imbalance (SMOTE or class weights)
- Remove redundant features

**Model Options**:
- Logistic Regression
- Decision Trees
- Random Forest
- XGBoost
- Neural Networks

**Fairness Analysis**:
- Check for bias across protected attributes
- Disparate impact analysis
- Equalized odds evaluation

## Installation

```bash
# Install UCI ML Repository package
pip install ucimlrepo

# Other dependencies
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Usage

### Running the Notebooks

```bash
# Heart Disease Prediction
jupyter notebook heart_disease_prediction.ipynb

# Income Classification
jupyter notebook income_classification.ipynb
```

### Example Code

**Heart Disease**:
```python
from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import RandomForestClassifier

# Load data
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict risk
risk_prediction = model.predict(X_test)
```

**Income Classification**:
```python
from ucimlrepo import fetch_ucirepo
from sklearn.linear_model import LogisticRegression

# Load data
adult = fetch_ucirepo(id=2)
X = adult.data.features
y = adult.data.targets

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict income level
income_prediction = model.predict(X_test)
```

## Key Insights

### Heart Disease

**Risk Factors**:
- Age and sex are significant predictors
- Chest pain type strongly correlates with disease
- Exercise-induced symptoms indicate risk
- Cholesterol levels show moderate correlation

**Clinical Value**:
- Early warning system
- Prioritize high-risk patients
- Guide further testing
- Cost-effective screening

### Income Classification

**Socioeconomic Patterns**:
- Education level highly predictive
- Occupation type matters significantly
- Hours worked per week correlates with income
- Marital status shows relationships

**Policy Implications**:
- Education investment importance
- Workforce training needs
- Economic mobility factors
- Regional disparities

## Ethical Considerations

**Medical AI**:
- Models assist, not replace, doctors
- False negatives have serious consequences
- Explainability is critical
- Privacy and data security
- Regulatory compliance (HIPAA, GDPR)

**Socioeconomic AI**:
- Risk of perpetuating biases
- Protected attribute sensitivity
- Fairness across demographics
- Transparency in decision-making
- Responsible deployment

## Performance Goals

**Heart Disease**:
- Minimize false negatives (high recall)
- Balance sensitivity and specificity
- ROC-AUC > 0.85 target
- Clinical validation required

**Income Classification**:
- Accuracy > 80%
- Fairness metrics across groups
- Balanced precision and recall
- Interpretable features

## Dataset Citations

**Heart Disease Dataset**:
- Janosi, Andras, Steinbrunn, William, Pfisterer, Matthias, and Detrano, Robert. (1988). Heart Disease. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

**Adult Dataset**:
- Becker, Barry and Kohavi, Ronny. (1996). Adult. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

## Future Work

**Heart Disease**:
- Deep learning models
- Feature importance analysis
- Ensemble methods
- External validation
- Integration with EHR systems

**Income Classification**:
- Fairness-aware algorithms
- Causal inference
- Temporal analysis
- Geographic segmentation
- Intersectionality analysis

## References

- UCI Machine Learning Repository: https://archive.ics.uci.edu/ml/
- ucimlrepo package: https://github.com/uci-ml-repo/ucimlrepo
- Scikit-learn documentation: https://scikit-learn.org/
- Fairness in ML: https://fairmlbook.org/

## Disclaimer

**Medical Predictions**:
These models are for educational and research purposes only. They should not be used for actual medical diagnosis or treatment decisions. Always consult qualified healthcare professionals for medical advice.

**Socioeconomic Analysis**:
Models may reflect historical biases in data. Results should be interpreted carefully and used responsibly for policy decisions.

---

Both projects demonstrate responsible ML practices in sensitive domains.
