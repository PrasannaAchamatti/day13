import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

df = pd.read_csv("housing.csv")

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="total_rooms", y="population")
plt.title("total_rooms vs population")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="housing_median_age", y="ocean_proximity")
plt.xticks(rotation=45)
plt.title("hosing age vs ocean proximity")
plt.show()

