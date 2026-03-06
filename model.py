import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib

# ─── GENERATE SYNTHETIC FINANCIAL DATA ───
np.random.seed(42)
n_samples = 2000

def generate_financial_data():
    data = {
        'age': np.random.randint(22, 65, n_samples),
        'income': np.random.randint(20000, 200000, n_samples),
        'loan_amount': np.random.randint(5000, 500000, n_samples),
        'credit_score': np.random.randint(300, 850, n_samples),
        'employment_years': np.random.randint(0, 40, n_samples),
        'existing_debt': np.random.randint(0, 100000, n_samples),
        'num_credit_cards': np.random.randint(0, 10, n_samples),
        'missed_payments': np.random.randint(0, 10, n_samples),
        'loan_purpose': np.random.choice(
            ['home', 'car', 'education', 'business', 'personal'], 
            n_samples
        ),
        'marital_status': np.random.choice(
            ['single', 'married', 'divorced'], 
            n_samples
        )
    }
    
    df = pd.DataFrame(data)
    
    # Generate risk label based on rules
    conditions = (
        (df['credit_score'] < 580) |
        (df['missed_payments'] > 3) |
        (df['existing_debt'] / (df['income'] + 1) > 0.6) |
        (df['loan_amount'] / (df['income'] + 1) > 5)
    )
    
    medium_conditions = (
        (df['credit_score'].between(580, 670)) |
        (df['missed_payments'].between(1, 3)) |
        (df['existing_debt'] / (df['income'] + 1).between(0.3, 0.6))
    )
    
    df['risk_level'] = 'Low'
    df.loc[medium_conditions, 'risk_level'] = 'Medium'
    df.loc[conditions, 'risk_level'] = 'High'
    
    return df

# Generate data
df = generate_financial_data()

# Encode categorical columns
le_purpose = LabelEncoder()
le_marital = LabelEncoder()
le_risk = LabelEncoder()

df['loan_purpose_encoded'] = le_purpose.fit_transform(df['loan_purpose'])
df['marital_status_encoded'] = le_marital.fit_transform(df['marital_status'])
df['risk_encoded'] = le_risk.fit_transform(df['risk_level'])

# Features
features = [
    'age', 'income', 'loan_amount', 'credit_score',
    'employment_years', 'existing_debt', 'num_credit_cards',
    'missed_payments', 'loan_purpose_encoded', 'marital_status_encoded'
]

X = df[features]
y = df['risk_encoded']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, 
      target_names=le_risk.classes_))

# Save everything
joblib.dump(model, 'risk_model.pkl')
joblib.dump(le_purpose, 'le_purpose.pkl')
joblib.dump(le_marital, 'le_marital.pkl')
joblib.dump(le_risk, 'le_risk.pkl')
joblib.dump(features, 'model_features.pkl')

print("All models saved successfully!")