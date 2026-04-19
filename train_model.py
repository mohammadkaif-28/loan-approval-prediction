import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Load dataset
data = pd.read_csv("2 loan_approval_data.csv")

# Separate categorical and numerical columns
categorical_cols = data.select_dtypes(include=["object", "string"]).columns
numerical_cols = data.select_dtypes(include=["number"]).columns

# Imputation
num_imp = SimpleImputer(strategy="mean")
data[numerical_cols] = num_imp.fit_transform(data[numerical_cols])

cat_imp = SimpleImputer(strategy="most_frequent")
data[categorical_cols] = cat_imp.fit_transform(data[categorical_cols])

# Drop unnecessary column
if "Applicant_ID" in data.columns:
    data = data.drop("Applicant_ID", axis=1)

# Label Encoding
edu_encoder = LabelEncoder()
target_encoder = LabelEncoder()

data["Education_Level"] = edu_encoder.fit_transform(data["Education_Level"])
data["Loan_Approved"] = target_encoder.fit_transform(data["Loan_Approved"])

# One Hot Encoding
cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]

ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoded = ohe.fit_transform(data[cols])

encoded_data = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(cols),
    index=data.index
)

data = pd.concat([data.drop(columns=cols), encoded_data], axis=1)

# Feature engineering
data["DTI_Ratio_sq"] = data["DTI_Ratio"] ** 2
data["Credit_Score_sq"] = data["Credit_Score"] ** 2

# Features and target
X = data.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio"])
y = data["Loan_Approved"]

# Save final feature column names
feature_columns = X.columns.tolist()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model
model = GaussianNB()
model.fit(X_train_scaled, y_train)

# Prediction
y_pred = model.predict(X_test_scaled)

# Evaluation
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision :", precision_score(y_test, y_pred, zero_division=0))
print("Recall :", recall_score(y_test, y_pred, zero_division=0))
print("F1 :", f1_score(y_test, y_pred, zero_division=0))
print("Confusion Matrix :\n", confusion_matrix(y_test, y_pred))

# Save files
joblib.dump(model, "loan_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(num_imp, "num_imputer.pkl")
joblib.dump(cat_imp, "cat_imputer.pkl")
joblib.dump(edu_encoder, "label_encoder_education.pkl")
joblib.dump(target_encoder, "label_encoder_target.pkl")
joblib.dump(ohe, "onehot_encoder.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")

print("\nAll model files saved successfully.")