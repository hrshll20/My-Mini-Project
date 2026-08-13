import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib # To save the trained model
import isodate # For parsing video durations
import warnings

warnings.filterwarnings('ignore') # Suppress warnings for cleaner output

# --- Data Loading and Initial Exploration ---
# Ensure 'youtube_channel_real_performance_analytics.csv' is in the 'data' subfolder
try:
    df = pd.read_csv('data/youtube_channel_real_performance_analytics.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'youtube_channel_real_performance_analytics.csv' not found.")
    print("Please ensure the dataset is in a 'data' subfolder within your project directory.")
    exit()

print("\n--- Initial Data Overview ---")
print(df.head())
print("\n--- Data Info ---")
df.info()
print("\n--- Missing Values Before Cleaning ---")
print(df.isnull().sum())

# --- Data Cleaning ---
print("\n--- Starting Data Cleaning ---")
# Drop rows with any missing values for simplicity, as per project guide
df.dropna(inplace=True)
print("Missing values after dropping NaNs:")
print(df.isnull().sum())

# Convert 'Video Publish Time' to datetime format
df['Video Publish Time'] = pd.to_datetime(df['Video Publish Time'])
print("'Video Publish Time' converted to datetime.")

# Convert 'Video Duration' from ISO 8601 format (e.g., 'PT10M30S') to total seconds
try:
    df['Video Duration'] = df['Video Duration'].apply(lambda x: isodate.parse_duration(x).total_seconds())
    print("'Video Duration' converted to seconds.")
except Exception as e:
    print(f"Error converting 'Video Duration': {e}. Ensure 'isodate' is installed and data format is correct.")
    # If conversion fails, you might want to drop the column or handle it differently
    df['Video Duration'] = 0 # Fallback to 0 or drop column if critical

print("\n--- Data Info After Cleaning and Type Conversion ---")
df.info()

# --- Exploratory Data Analysis (EDA) ---
print("\n--- Starting EDA ---")

# 1. Distribution of Video Durations (Histogram)
plt.figure(figsize=(10, 6))
sns.histplot(df['Video Duration'], bins=30, kde=True)
plt.title('Distribution of Video Durations')
plt.xlabel('Video Duration (seconds)')
plt.ylabel('Frequency')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 2. Distribution of Estimated Revenue (Histogram)
plt.figure(figsize=(10, 6))
sns.histplot(df['Estimated Revenue (USD)'], bins=30, kde=True, color='green')
plt.title('Distribution of Estimated Revenue')
plt.xlabel('Estimated Revenue (USD)')
plt.ylabel('Frequency')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 3. Scatter Plot: Views vs. Estimated Revenue
plt.figure(figsize=(10, 6))
sns.scatterplot(x=df['Views'], y=df['Estimated Revenue (USD)'], alpha=0.6)
plt.title('Views vs. Estimated Revenue')
plt.xlabel('Views')
plt.ylabel('Estimated Revenue (USD)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


# 4. Correlation Heatmap
print("\n--- Generating Correlation Heatmap (this might take a moment) ---")
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
plt.figure(figsize=(20, 18)) # Increased size for better readability
sns.heatmap(corr, cmap='coolwarm', annot=False, fmt='.2f') # annot=False to avoid clutter on large matrix
plt.title('Correlation Heatmap of Numerical Features')
plt.tight_layout()
plt.show()

# 5. Top Performers by Revenue (Table Output)
top_videos = df.sort_values(by='Estimated Revenue (USD)', ascending=False).head(10)
print("\n--- Top 10 Videos by Estimated Revenue ---")
print(top_videos[['ID', 'Estimated Revenue (USD)', 'Views', 'Subscribers', 'Video Publish Time']])


# --- Feature Engineering ---
print("\n--- Starting Feature Engineering ---")
df['Revenue per View'] = df['Estimated Revenue (USD)'] / df['Views']
df['Revenue per View'].replace([np.inf, -np.inf], np.nan, inplace=True)
df['Revenue per View'].fillna(0, inplace=True) # Fill NaNs (from division by zero) with 0
print("'Revenue per View' created.")

# CORRECTION: Changed 'Comments' to 'New Comments' based on typical dataset column names
df['Engagement Rate'] = (df['Likes'] + df['Shares'] + df['New Comments']) / df['Views'] * 100
df['Engagement Rate'].replace([np.inf, -np.inf], np.nan, inplace=True)
df['Engagement Rate'].fillna(0, inplace=True) # Fill NaNs (from division by zero) with 0
print("'Engagement Rate' created.")


# --- Predictive Modeling: Estimate Revenue ---
print("\n--- Starting Predictive Modeling ---")
# Ensure 'New Comments' is included in features if used for Engagement Rate
features = ['Views', 'Subscribers', 'Likes', 'Shares', 'New Comments', 'Engagement Rate', 'Video Duration', 'Impressions', 'Video Thumbnail CTR (%)']
target = 'Estimated Revenue (USD)'

# Ensure no NaNs in selected features or target for modeling
df_model_ready = df[features + [target]].dropna()

X = df_model_ready[features]
y = df_model_ready[target]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# Train Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Random Forest Model Trained.")

# Predict and Evaluate the Model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\n--- Model Evaluation ---")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2): {r2:.2f}")

# --- Feature Importance (Insights from Model) ---
print("\n--- Feature Importance ---")
importances = model.feature_importances_
feature_importance_df = pd.DataFrame({'Feature': features, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
print(feature_importance_df)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df)
plt.title("Feature Importance in Revenue Prediction")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# --- Save the trained model for the dashboard ---
joblib.dump(model, 'youtube_revenue_predictor.pkl')
print("\nModel saved as 'youtube_revenue_predictor.pkl'.")