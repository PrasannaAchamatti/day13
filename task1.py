import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

df = pd.read_csv("housing.csv")

plt.figure(figsize=(8,5))
sns.histplot(df["median_house_value"], kde=True, bins=30)
plt.title("Distribution of House Prices")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()

price_skewness = skew(df["median_house_value"])
price_kurtosis = kurtosis(df["median_house_value"])

print("Skewness:", price_skewness)
print("Kurtosis:", price_kurtosis)

plt.figure(figsize=(8,5))
sns.countplot(data=df, x="housing_median_age", order=df["housing_median_age"].value_counts().index)
plt.title("count hosing age")
plt.xticks(rotation=45)
plt.show()
