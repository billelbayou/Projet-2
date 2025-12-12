import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = sns.load_dataset('titanic')
print(df.head())

print(df.info())

print(df.describe())
columns = df.columns.to_list()
for column in columns :
    missing_values = df[column].isnull().sum()
    print(f"There is {missing_values} in {column} column")

print(df.dtypes)

def detect_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outliers

numeric_df = df.select_dtypes(include=np.number)

skewed_features = []
for column in numeric_df.columns :
    outlier_data = detect_outliers_iqr(df, column=column)
    num_outliers = len(outlier_data)
    
    if num_outliers > 0:
        skewed_features.append(column)
        print(f"Column '{column}': Found {num_outliers} outliers.")
    else:
        print(f"Column '{column}': No outliers")

plt.figure(figsize=(15, 8))

for i, feature in enumerate(numeric_df, 1):
    plt.subplot(3, 2, i) # Creates a 2x2 grid of plots
    # Use sns.histplot for current Seaborn versions
    sns.histplot(df[feature], kde=True, bins=30)
    plt.title(f'Distribution of {feature}', fontsize=14)
    plt.xlabel(feature, fontsize=12)
    plt.ylabel('Frequency/Density', fontsize=12)

plt.tight_layout()
plt.show()

categorical_features = df.select_dtypes(include=["object", "category"])

plt.figure(figsize=(12, 5))

for i, feature in enumerate(categorical_features, 1):
    plt.subplot(3, 3, i)
    # Use countplot to show the frequency of each category
    sns.countplot(x=feature, data=df, palette='viridis')
    plt.title(f'Distribution of {feature.capitalize()}', fontsize=14)
    plt.xlabel(feature.capitalize(), fontsize=12)
    plt.ylabel('Count', fontsize=12)

plt.tight_layout()
plt.show()

corr_with_survived = df.corr(numeric_only=True)['survived'].sort_values(ascending=False)
print(corr_with_survived)
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', center=0, fmt='.2f', square=True, linewidths=1)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()

for column in numeric_df.columns :
    df[column].fillna(df[column].median(), inplace=True)
    
for column in categorical_features.columns :
    df[column].fillna(df[column].mode()[0], inplace=True)
df.drop_duplicates(inplace=True)
df.drop(columns=["deck"], inplace=True)
df.drop(columns=["alive"], inplace=True)
df.drop(columns=["class"], inplace=True)
df.drop(columns=["adult_male"], inplace=True)

df["FamilySize"] = df["sibsp"] + df["parch"] + 1
df.drop(columns=['sibsp', 'parch'], inplace=True)
df["IsAlone"] = df["FamilySize"] == 1

le_sex = LabelEncoder()
df["sex"] = le_sex.fit_transform(df["sex"])
df = pd.get_dummies(df, columns=['embarked'], prefix='embarked')
df = pd.get_dummies(df, columns=['embark_town'], prefix='embark_town')
df = pd.get_dummies(df, columns=['who'], prefix='who')

# for column in skewed_features :
#     df[column] = np.log(df[column] + 1)

numeric_df = df.select_dtypes(include=["int64", "float64"])
scaler = MinMaxScaler()
for column in ["age", "fare"] :
    # Select as a DataFrame using double brackets [[ ]]
    df[[column]] = scaler.fit_transform(df[[column]])

X = df.drop('survived', axis=1)
y = df['survived']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

lr_model = LogisticRegression(max_iter=500, random_state=42)
lr_model.fit(X_train, y_train)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)
acc_lr = accuracy_score(y_test, y_pred_lr)
cm_lr = confusion_matrix(y_test, y_pred_lr)
print(classification_report(y_test, y_pred_lr))

y_pred_knn = knn_model.predict(X_test)
acc_knn = accuracy_score(y_test, y_pred_knn)
cm_knn = confusion_matrix(y_test, y_pred_knn)
print(classification_report(y_test, y_pred_knn))

comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'K-Nearest Neighbors'],
    'Accuracy': [acc_lr, acc_knn]
})

print(comparison)
print(f"Best model is {comparison['Model'][comparison['Accuracy'].idxmax()]}")