import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("campaigns.csv")


print("Dataset:\n", df)


df["CTR"] = df["Clicks"] / df["Impressions"]
df["Conversion_Rate"] = df["Conversions"] / df["Clicks"]
df["ROI"] = (df["Revenue"] - df["Budget"]) / df["Budget"]


print("\nAfter Calculations:\n", df)


result = df.groupby("Channel")[["CTR", "Conversion_Rate", "ROI"]].mean()

print("\nAverage Performance by Channel:\n", result)


df.groupby("Channel")["ROI"].mean().plot(kind="bar")

plt.title("Average ROI by Channel")
plt.xlabel("Channel")
plt.ylabel("ROI")

plt.savefig("roi_graph.png")
plt.clf()   


print("\n===== DATA INFO =====")
print(df.info())

print("\n===== DATA DESCRIPTION =====")
print(df.describe())


df.groupby("Channel")["CTR"].mean().plot(kind="bar")

plt.title("Average CTR by Channel")
plt.xlabel("Channel")
plt.ylabel("CTR")

plt.savefig("ctr_graph.png")
plt.clf()


df.groupby("Channel")["Conversion_Rate"].mean().plot(kind="bar")

plt.title("Average Conversion Rate by Channel")
plt.xlabel("Channel")
plt.ylabel("Conversion Rate")

plt.savefig("conversion_graph.png")
plt.clf()



from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


df["High_ROI"] = df["ROI"] > 1


X = df[["Budget", "Clicks", "Conversions"]]


y = df["High_ROI"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

print("\n===== MODEL ACCURACY =====")
print("Accuracy:", accuracy)