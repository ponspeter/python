# ==============================
# Linear Regression Example (Day 5)
# ==============================

# 1️⃣ Import libraries
import pandas as pd                     # For loading and handling data
from sklearn.model_selection import train_test_split  # To split data into training/testing sets
from sklearn.linear_model import LinearRegression    # To create a linear regression model
from sklearn.metrics import mean_squared_error, r2_score  # To evaluate model
import matplotlib.pyplot as plt         # For plotting
import seaborn as sns                   # For nicer plots

sns.set(style="whitegrid")  # Set seaborn style for nicer visuals

# 2️⃣ Load dataset
df = pd.read_csv("students.csv")      # Load CSV file into a DataFrame
print("Initial Data:")
print(df)

# 3️⃣ Clean data
df["age"] = df["age"].fillna(df["age"].mean())  # Fill missing ages with average age
df = df.dropna(subset=["score"])                # Drop rows with missing scores
df = df.drop_duplicates()                       # Remove duplicate rows
print("\nCleaned Data:")
print(df)

# 4️⃣ Select features and target
X = df[["study_hours", "age"]]  # Features (inputs) for prediction
y = df["score"]                 # Target variable (output we want to predict)

# 5️⃣ Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# 80% of data → train model
# 20% of data → test model
# random_state=42 ensures the split is reproducible

# 6️⃣ Create and train linear regression model
model = LinearRegression()      # Initialize the model
model.fit(X_train, y_train)     # Train (fit) model using training data
# The model finds the best coefficients (slope) and intercept that minimize prediction error

print("\nModel Coefficients (impact of each feature):")
print(model.coef_)              # How much each feature affects the score
print("Model Intercept (starting point):")
print(model.intercept_)         # Predicted score when all features = 0

# 7️⃣ Make predictions on the test set
y_pred = model.predict(X_test)  # Model predicts scores for X_test
print("\nPredicted scores:", y_pred)
print("Actual scores:", y_test.values)

# 8️⃣ Evaluate model performance
mse = mean_squared_error(y_test, y_pred)  # Mean Squared Error
r2 = r2_score(y_test, y_pred)             # R² score (how well variance is explained)

print("\nModel Performance:")
print("Mean Squared Error:", mse)
print("R² Score:", r2)

# 9️⃣ Visualize predictions vs actual (scatter plot)
plt.scatter(X_test["study_hours"], y_test, color="blue", label="Actual Scores")
plt.scatter(X_test["study_hours"], y_pred, color="red", label="Predicted Scores")

# Draw lines showing prediction error for each point
for i in range(len(X_test)):
    plt.plot([X_test["study_hours"].iloc[i], X_test["study_hours"].iloc[i]],
             [y_test.iloc[i], y_pred[i]], color="gray", linestyle="--")

plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.title("Actual vs Predicted Scores with Regression Errors")
plt.legend()
plt.show()
