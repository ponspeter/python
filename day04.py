# ==============================
# Day 4: Load & Explore Dataset
# Libraries: pandas, matplotlib, seaborn
# ==============================

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Visualization settings
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# 2. Load dataset
# Make sure students.csv is in the same folder
df = pd.read_csv("students.csv")

print("=== First 5 Rows ===")
print(df.head(), "\n")

# 3. Basic exploration
print("=== Dataset Shape ===")
print(df.shape, "\n")

print("=== Columns ===")
print(df.columns.tolist(), "\n")

print("=== Info ===")
print(df.info(), "\n")

print("=== Descriptive Statistics ===")
print(df.describe(), "\n")

# 4. Check missing values
print("=== Missing Values ===")
print(df.isnull().sum(), "\n")

# Visualize missing values
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.show()

# 5. Data Cleaning
# Fill missing age with mean
df["age"] = df["age"].fillna(df["age"].mean())

# Drop rows with missing score
df = df.dropna(subset=["score"])

# Drop duplicates (if any)
df = df.drop_duplicates()

print("=== After Cleaning ===")
print(df.isnull().sum(), "\n")

# show students who studied more than 3 hours
print(df[df["study_hours"] > 3])

# average score by gender
print(df.groupby("gender")["score"].mean())

# 6. Visualizations

# Histogram: Score distribution
sns.histplot(df["score"], bins=20, kde=True)
plt.title("Score Distribution")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

# Boxplot: Study hours
sns.boxplot(x=df["study_hours"])
plt.title("Study Hours Boxplot")
plt.xlabel("Study Hours")
plt.show()

# Count plot: Gender
sns.countplot(x="gender", data=df)
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

# Scatter plot: Study hours vs Score
sns.scatterplot(x="study_hours", y="score", data=df)
plt.title("Study Hours vs Score")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.show()

# Correlation heatmap
corr = df.corr(numeric_only=True)

sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# 7. Simple insights
print("=== Simple Insights ===")
print("- Average score:", df["score"].mean())
print("- Max study hours:", df["study_hours"].max())
print("- Strong correlation suggests study_hours impacts score")