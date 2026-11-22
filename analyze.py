from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
out = Path("output")
out.mkdir(exist_ok=True)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from dataset import load
from sklearn.preprocessing import PolynomialFeatures

x, y = load(*sys.argv[1:])
x.describe(include="all").to_csv(out / "summary.csv")
train, test, a, b = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
)
numbers = x.select_dtypes(include="number").columns.tolist()
categories = x.columns.difference(numbers).tolist()
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
    (OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
)
model = make_pipeline(
    prep, make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
)
model.fit(train, a)
pred = model.predict(test)
print("MAE", metrics.mean_absolute_error(b, pred), "R2", metrics.r2_score(b, pred))
plt.scatter(b, pred, alpha=0.65)
plt.plot([b.min(), b.max()], [b.min(), b.max()], "k--")
plt.xlabel("Observed")
plt.ylabel("Predicted")
plt.tight_layout()
plt.savefig(out / "evaluation.png")
