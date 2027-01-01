import matplotlib.pyplot as plt
from train import load_data

X, y = load_data()
X["Churn"] = y

X.groupby("Contract")["Churn"].mean().plot(kind="bar")
plt.tight_layout()
plt.savefig("chart.png")