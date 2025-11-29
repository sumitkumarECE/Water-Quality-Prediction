# ##########
# IMPROVED WATER QUALITY PREDICTION MODEL
# Fixes: Feature Engineering, Scaling, Outlier Handling, Better Validation
# ##########

import pandas as pd
import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

# #########
# 1. LOAD AND PREPARE DATA
# #########

# Load dataset
df = pd.read_csv('PB_All_2000_2021.csv', sep=';')
print(f"✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# Convert date
df['date'] = pd.to_datetime(df['date'], format='%d.%m.%Y')
df = df.sort_values(by=['id', 'date']).reset_index(drop=True)

# Define pollutants
pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
print(f"✓ Target pollutants: {', '.join(pollutants)}")

# ##########
# 2. FEATURE ENGINEERING (THIS IS THE KEY IMPROVEMENT!)
# ##########

df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['quarter'] = df['date'].dt.quarter
df['day_of_year'] = df['date'].dt.dayofyear

# Cyclical encoding for seasonality
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

# Create lag features for each station (captures trends)
for pollutant in pollutants:
    df[f'{pollutant}_lag1'] = df.groupby('id')[pollutant].shift(1)
    df[f'{pollutant}_lag2'] = df.groupby('id')[pollutant].shift(2)
    df[f'{pollutant}_rolling_mean'] = df.groupby('id')[pollutant].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean()
    )

print(f"✓ Created temporal features: year, month, quarter, day_of_year")
print(f"✓ Created cyclical features: month_sin, month_cos")
print(f"✓ Created lag features for trend capture")

# ##########
# 3. OUTLIER DETECTION AND HANDLING
# ##########


def detect_outliers_iqr(df, columns):
    """Remove outliers using IQR method"""
    outlier_mask = pd.Series([False] * len(df))
    
    for col in columns:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR  # 3 IQR instead of 1.5 for less aggressive filtering
            upper_bound = Q3 + 3 * IQR
            
            outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
            outlier_mask |= outliers
            
            if outliers.sum() > 0:
                print(f"  {col}: {outliers.sum()} outliers detected")
    
    return ~outlier_mask

# Apply outlier detection
outlier_mask = detect_outliers_iqr(df, pollutants)
df_clean = df[outlier_mask].copy()
print(f"✓ Removed {len(df) - len(df_clean)} outlier rows")
print(f"✓ Clean dataset: {df_clean.shape[0]} rows")

# 
# 4. DROP MISSING VALUES AND PREPARE FEATURES
# 

print("Missing values before dropping:")
print(df_clean[pollutants].isnull().sum())

df_clean = df_clean.dropna(subset=pollutants)
print(f"\n✓ Final dataset: {df_clean.shape[0]} rows")

# ##########
# 5. FEATURE SELECTION AND ENCODING
# ##########

# Select features
feature_cols = ['year', 'month', 'quarter', 'day_of_year', 'month_sin', 'month_cos']

# Add lag features (only use rows where lags exist)
lag_features = [col for col in df_clean.columns if 'lag' in col or 'rolling' in col]
feature_cols.extend(lag_features)

# Drop rows with NaN in lag features
df_clean = df_clean.dropna(subset=feature_cols)
print(f"✓ Dataset after removing lag NaNs: {df_clean.shape[0]} rows")

# Create feature matrix
X = df_clean[['id'] + feature_cols].copy()
y = df_clean[pollutants].copy()

# One-hot encode station IDs
X_encoded = pd.get_dummies(X, columns=['id'], drop_first=False)
print(f"✓ Feature matrix shape: {X_encoded.shape}")
print(f"✓ Features: {len(X_encoded.columns)} total")

# ###########
# 6. SCALING (IMPORTANT FOR MODEL PERFORMANCE!)
# ###########

# Use RobustScaler (better for data with outliers)
scaler = RobustScaler()
feature_names = X_encoded.columns
X_scaled = pd.DataFrame(
    scaler.fit_transform(X_encoded),
    columns=feature_names,
    index=X_encoded.index
)
print("✓ Applied RobustScaler to features")

# ############
# 7. TRAIN-TEST SPLIT WITH STRATIFICATION
# ############

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, 
    test_size=0.2, 
    random_state=42,
    shuffle=True  # Ensure random sampling
)

print(f"Our Training set: {X_train.shape[0]} samples")
print(f"& Our Test set: {X_test.shape[0]} samples")

# #############
# 8. MODEL TRAINING (IMPROVED HYPERPARAMETERS)
# #############
# Better hyperparameters for RandomForest

model = MultiOutputRegressor(
    RandomForestRegressor(
        n_estimators=200,          # More trees
        max_depth=15,              # Prevent overfitting
        min_samples_split=5,       # Minimum samples to split
        min_samples_leaf=2,        # Minimum samples in leaf
        max_features='sqrt',       # Feature sampling
        random_state=42,
        n_jobs=-1                  # Use all CPU cores
    )
)

print("Training model... (this may take a minute)")
model.fit(X_train, y_train)
print("✓ Model training complete!")

# ###########
# 9. MODEL EVALUATION
# ###########

y_pred = model.predict(X_test)

print("\n📊 MODEL PERFORMANCE METRICS:\n")
print(f"{'Pollutant':<10} {'MSE':<12} {'RMSE':<12} {'MAE':<12} {'R²':<12}")
print("-" * 60)

for i, pollutant in enumerate(pollutants):
    mse = mean_squared_error(y_test.iloc[:, i], y_pred[:, i])
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test.iloc[:, i], y_pred[:, i])
    r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
    
    # Color coding for R² score
    if r2 > 0.7:
        status = "✅ Excellent"
    elif r2 > 0.5:
        status = "✓ Good"
    elif r2 > 0.3:
        status = "⚠️ Fair"
    else:
        status = "❌ Poor"
    
    print(f"{pollutant:<10} {mse:<12.2f} {rmse:<12.2f} {mae:<12.2f} {r2:<12.3f} {status}")

# Overall model performance
overall_r2 = r2_score(y_test, y_pred)
print(f"\n🎯 Overall R² Score: {overall_r2:.3f}")

# ###########
# 10. CROSS-VALIDATION (OPTIONAL BUT RECOMMENDED)
# ###########

print("Running cross-validation... (this may take a few minutes)")
cv_scores = cross_val_score(
    model, X_scaled, y, 
    cv=5, 
    scoring='r2',
    n_jobs=-1
)

print(f"✓ CV R² Scores: {cv_scores}")
print(f"✓ Mean CV R²: {cv_scores.mean():.3f} (± {cv_scores.std():.3f})")

# =======###########
# 11. FEATURE IMPORTANCE ANALYSIS
# =======###########


# Get feature importance for each target

for i, pollutant in enumerate(pollutants):
    importances = model.estimators_[i].feature_importances_
    top_features = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(10)
    
    print(f"\n📌 Top 10 features for {pollutant}:")
    for idx, row in top_features.iterrows():
        print(f"   {row['feature']:<30} {row['importance']:.4f}")

# =======###########
# 12. SAVE MODEL
# =======###########

joblib.dump(model, 'pollution_model_improved.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')
joblib.dump(feature_names.tolist(), 'model_columns.pkl')

print("✓ Model saved: pollution_model_improved.pkl")
print("✓ Scaler saved: feature_scaler.pkl")
print("✓ Columns saved: model_columns.pkl")

# =======###########
# 13. EXAMPLE PREDICTION
# =======###########

def predict_pollutants(station_id, year, model, scaler, feature_names):
    """Make prediction for a given station and year"""
    
    # Get historical data for lag features
    historical = df_clean[df_clean['id'] == int(station_id)].tail(3)
    
    if len(historical) == 0:
        print(f"⚠️ No historical data for station {station_id}")
        return None
    
    # Create input features
    input_data = {
        'year': year,
        'month': 6,  # Example: June
        'quarter': 2,
        'day_of_year': 150,
        'month_sin': np.sin(2 * np.pi * 6 / 12),
        'month_cos': np.cos(2 * np.pi * 6 / 12),
    }
    
    # Add lag features from historical data
    for pollutant in pollutants:
        if len(historical) >= 1:
            input_data[f'{pollutant}_lag1'] = historical[pollutant].iloc[-1]
        if len(historical) >= 2:
            input_data[f'{pollutant}_lag2'] = historical[pollutant].iloc[-2]
        if len(historical) >= 1:
            input_data[f'{pollutant}_rolling_mean'] = historical[pollutant].mean()
    
    # Create DataFrame
    input_df = pd.DataFrame([input_data])
    
    # One-hot encode station ID
    for col in feature_names:
        if col.startswith('id_'):
            input_df[col] = 1 if col == f'id_{station_id}' else 0
    
    # Ensure all columns exist
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0
    
    # Reorder columns to match training
    input_df = input_df[feature_names]
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    
    return prediction

# Test prediction
station_test = 22
year_test = 2024

print(f"\n🔮 Prediction for Station {station_test} in {year_test}:")
prediction = predict_pollutants(station_test, year_test, model, scaler, feature_names)

if prediction is not None:
    for pollutant, value in zip(pollutants, prediction):
        print(f"   {pollutant:<6} {value:>8.2f} mg/L")


# # ###########
# # 14. VISUAL ACCURACY PLOTS (Predicted vs Actual)
# # ###########

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score

print("\nGenerating accuracy plots...")

# Make sure y_test and y_pred exist in the same runtime:
try:
    y_test
    y_pred
except NameError:
    raise RuntimeError("⚠️ Please keep this code after model evaluation where y_test and y_pred are defined.")

pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']

# 1️⃣ Scatter Plot: Predicted vs Actual
for i, pollutant in enumerate(pollutants):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test.iloc[:, i], y_pred[:, i], alpha=0.6, edgecolor='k')
    plt.xlabel(f"Actual {pollutant} values")
    plt.ylabel(f"Predicted {pollutant} values")
    plt.title(f"{pollutant}: Predicted vs Actual (R² = {r2_score(y_test.iloc[:, i], y_pred[:, i]):.2f})")
    plt.plot(
        [y_test.iloc[:, i].min(), y_test.iloc[:, i].max()],
        [y_test.iloc[:, i].min(), y_test.iloc[:, i].max()],
        'r--'
    )
    plt.tight_layout()
    plt.savefig(f"{pollutant}_pred_vs_actual.png")
    plt.close()

print("✅ Scatter plots saved for each pollutant.")

# 2️⃣ Bar Chart: R² per pollutant
r2_values = [r2_score(y_test.iloc[:, i], y_pred[:, i]) for i in range(len(pollutants))]
plt.figure(figsize=(8, 5))
sns.barplot(x=pollutants, y=r2_values, palette="viridis")
plt.ylim(0, 1)
plt.ylabel("R² Score")
plt.title("Model Accuracy per Pollutant (R²)")
for i, val in enumerate(r2_values):
    plt.text(i, val + 0.01, f"{val:.2f}", ha='center', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig("model_accuracy_r2_bar_chart.png")
plt.close()

print("✅ Bar chart saved as model_accuracy_r2_bar_chart.png")


# # ###########
# # 15. EXTRA ACCURACY ANALYSIS (Residuals + Feature Importance)
# # ###########

import matplotlib.pyplot as plt
import numpy as np

print("\nSTEP 15: EXTRA ACCURACY ANALYSIS\n")

# 1️⃣ Residual Error Plot
residuals = y_test - y_pred
plt.figure(figsize=(6, 5))
plt.scatter(y_pred.mean(axis=1), residuals.mean(axis=1), alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel("Average Predicted Value")
plt.ylabel("Average Residual (Actual - Predicted)")
plt.title("Residual Error Analysis (All Pollutants)")
plt.tight_layout()
plt.savefig("residual_error_plot.png")
plt.close()
print("✅ Residual error plot saved.")

# 2️⃣ Feature Importance (averaged across pollutants)
importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)[:15]
plt.figure(figsize=(8, 5))
feat_imp.plot(kind='barh', color='skyblue')
plt.gca().invert_yaxis()
plt.title("Top 15 Important Features")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance_top15.png")
plt.close()
print("✅ Feature importance plot saved.")

# # ###########
# # 16. MULTI-POLLUTANT TREND COMPARISON (Actual vs Predicted)
# # ###########

# print("\nSTEP 16: MULTI-POLLUTANT TREND COMPARISON\n")

# import matplotlib.pyplot as plt
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# import numpy as np

# pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']

# for i, pollutant in enumerate(pollutants):
#     actual = y_test.iloc[:, i].values
#     predicted = y_pred[:, i]

#     # Calculate metrics for each pollutant
#     mae = mean_absolute_error(actual, predicted)
#     mse = mean_squared_error(actual, predicted)
#     rmse = np.sqrt(mse)
#     r2 = r2_score(actual, predicted)

#     print(f"\n📊 {pollutant} METRICS:")
#     print(f"Mean Absolute Error (MAE): {mae:.3f}")
#     print(f"Mean Squared Error (MSE): {mse:.3f}")
#     print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
#     print(f"R² Score: {r2:.3f}")

#     # Plot Actual vs Predicted trend for first 100 samples
#     plt.figure(figsize=(8, 5))
#     plt.plot(actual[:100], label=f'Actual {pollutant}', marker='o', linestyle='-')
#     plt.plot(predicted[:100], label=f'Predicted {pollutant}', marker='x', linestyle='--')
#     plt.xlabel("Sample Index")
#     plt.ylabel(f"{pollutant} Concentration (mg/L)")
#     plt.title(f"{pollutant}: Actual vs Predicted Trend (First 100 Samples)")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(f"{pollutant}_trend_comparison.png")
#     plt.close()
#     print(f"✅ {pollutant}_trend_comparison.png saved.")

# print("\n TREND COMPARISON COMPLETE,CHECK GENERATED PNG FILES.")
