# ============================================================
# 1. IMPORTS
# ============================================================
import os
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

# ============================================================
# 2. LOAD DATA
# ============================================================
train = pd.read_csv(os.path.join('data', 'train.csv'))
test = pd.read_csv(os.path.join('data', 'test.csv'))

# ============================================================
# 3. DEFINE FEATURES AND TARGET
# ============================================================
X = train.drop(labels='SalePrice', axis=1)
y = train['SalePrice']

# ============================================================
# 4. TRAIN/VALIDATION SPLIT
# ============================================================
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================================================
# 5. IDENTIFY COLUMN TYPES
# ============================================================
# Separate numeric and non-numeric columns so each can get
# an appropriate imputation strategy
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
non_numeric_cols = X_train.select_dtypes(exclude=['int64', 'float64']).columns

# ============================================================
# 6. IMPUTE MISSING VALUES — NUMERIC COLUMNS (KNN)
# ============================================================
# Fit the imputer on training data only, then apply the same
# fitted transform to validation and test data to avoid leakage
imputer = KNNImputer()
X_train[numeric_cols] = imputer.fit_transform(X=X_train[numeric_cols])
X_val[numeric_cols] = imputer.transform(X=X_val[numeric_cols])
test[numeric_cols] = imputer.transform(X=test[numeric_cols])

# ============================================================
# 7. IMPUTE MISSING VALUES — NON-NUMERIC COLUMNS (MODE)
# ============================================================
# Fill categorical columns using the TRAINING mode only, applied
# consistently across train/val/test to avoid leakage
for column in non_numeric_cols:
    mode_val = X_train[column].mode()[0]
    X_train[column] = X_train[column].fillna(mode_val)
    X_val[column] = X_val[column].fillna(mode_val)
    test[column] = test[column].fillna(mode_val)

# ============================================================
# 8. ONE-HOT ENCODE CATEGORICAL FEATURES ONLY
# ============================================================
# drop='first' avoids multicollinearity (dummy variable trap)
# handle_unknown='ignore' prevents errors on unseen categories in val/test
# ColumnTransformer applies OHE only to categorical columns and
# passes numeric columns through untouched
ohe = OneHotEncoder(drop='first', handle_unknown='ignore')
preprocessor = ColumnTransformer(transformers=[('cat', ohe, non_numeric_cols)], remainder='passthrough')

X_train = preprocessor.fit_transform(X=X_train)
X_val = preprocessor.transform(X=X_val)
test = preprocessor.transform(X=test)