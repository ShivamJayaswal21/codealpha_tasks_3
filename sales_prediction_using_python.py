import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("Advertising (1).csv")

df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
print("Missing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Performance:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

impact = pd.DataFrame(model.coef_, X.columns, columns=['Impact'])
print("\nAdvertising Impact on Sales:")
print(impact)

future_data = pd.DataFrame({
    'TV': [200],
    'Radio': [40],
    'Newspaper': [50]
})

future_sales = model.predict(future_data)
print("\nPredicted Sales for Future Advertising Spend:", future_sales[0])

plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()
