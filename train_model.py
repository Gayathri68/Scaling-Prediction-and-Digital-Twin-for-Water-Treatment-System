import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score
import joblib

def load_data(filepath):
    # Column names based on dataset description
    cols = [
        "Date", "Q-E", "ZN-E", "PH-E", "DBO-E", "DQO-E", "SS-E", "SSV-E", "SED-E", "COND-E",
        "PH-P", "DBO-P", "SS-P", "SSV-P", "SED-P", "COND-P", "PH-D", "DBO-D", "DQO-D", "SS-D",
        "SSV-D", "SED-D", "COND-D", "PH-S", "DBO-S", "DQO-S", "SS-S", "SSV-S", "SED-S", "COND-S",
        "RD-DBO-P", "RD-SS-P", "RD-SED-P", "RD-DBO-S", "RD-DQO-S", "RD-DBO-G", "RD-DQO-G", "RD-SS-G", "RD-SED-G"
    ]
    df = pd.read_csv(filepath, names=cols, na_values="?")
    return df

def derive_scaling_risk(row):
    """
    Derive a proxy for Scaling Risk based on input pH and Conductivity.
    High pH and High Conductivity typically elevate scaling risk.
    """
    ph = row['PH-E']
    cond = row['COND-E']
    
    # We define arbitrary but realistic-looking thresholds for the prototype.
    if pd.isna(ph) or pd.isna(cond):
        return np.nan
        
    if ph > 8.0 and cond > 1800:
        return 'High'
    elif (ph > 7.8 and cond > 1400) or (ph > 8.0) or (cond > 1800):
        return 'Medium'
    else:
        return 'Low'

def main():
    print("Loading data...")
    df = load_data("water-treatment.data")
    
    # Drop Date as it's not a predictive feature for the basic model
    df = df.drop(columns=["Date"])
    
    print("Generating Scaling Risk Target...")
    df['Scaling_Risk'] = df.apply(derive_scaling_risk, axis=1)
    
    # Drop rows where target couldn't be computed
    df = df.dropna(subset=['Scaling_Risk'])
    
    # Separate features and target
    X = df.drop(columns=['Scaling_Risk'])
    y = df['Scaling_Risk']
    
    print(f"Target distribution:\n{y.value_counts()}")
    
    print("Imputing missing values for features...")
    # Use median imputation for missing sensor features
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    print("Evaluating Model...")
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Saving model and preprocessors...")
    joblib.dump(model, "model.pkl")
    joblib.dump(imputer, "imputer.pkl")
    # Also save the columns so our dashboard knows the feature format
    joblib.dump(list(X.columns), "feature_columns.pkl")
    print("Done! Artifacts saved as model.pkl, imputer.pkl, and feature_columns.pkl.")

if __name__ == "__main__":
    main()
