import pandas as pd
import matplotlib.pyplot as plt

results = pd.read_csv(
    "cross_validation_summary.csv",
    header=[0, 1],
    index_col=0
)

means = results.xs("mean", axis=1, level=1)
stds = results.xs("std", axis=1, level=1)

means.plot(
    kind="bar",
    yerr=stds,
    capsize=3,
    figsize=(12, 6)
)

plt.title("Classification Model Performance")
plt.xlabel("Classification Model")
plt.ylabel("Mean Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(title="Evaluation Metrics")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()