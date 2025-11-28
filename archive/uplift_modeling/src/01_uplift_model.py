#　%%
#. ライブラリの読み込み
import os
from pathlib import Path
from config import load_hillstrom_refix

import joblib
import pandas as pd

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklift.models import TwoModels
from sklift.metrics import uplift_at_k, qini_auc_score
from sklift.viz import plot_uplift_by_percentile

import matplotlib.pyplot as plt
import seaborn as sns
sns.set()

#. データ読み込み
data = load_hillstrom_refix()

X_treat = data["X_treat_train"]
X_control = data["X_control_train"]
X_test  = data["X_test"]
y_treat = data["y_treat_train"]
y_control = data["y_control_train"]
y_test  = data["y_test"]
y_test_treatlest = data["y_test_treatlist"]

#. model
treat_model = LogisticRegression(
    C=0.01
    , random_state=42
)
control_model = LogisticRegression(
    C=0.01
    , random_state=42
)

#. 学習
treat_model.fit(X_treat, y_treat)
control_model.fit(X_control, y_control)

#. upliftスコア予測
treat_score = treat_model.predict_proba(X_test)
control_score = control_model.predict_proba(X_test)
uplift_scores = treat_score[:,1] - control_score[:,1]
uplift_scores[:10]

#. uplifr@30, qini auc
u30 = uplift_at_k(
    y_true=y_test,
    uplift=uplift_scores,
    treatment=y_test_treatlest,
    strategy="overall",
    k=0.3
)

qini = qini_auc_score(
    y_true=y_test,
    uplift=uplift_scores,
    treatment=y_test_treatlest
)

print("uplift@30%:", u30)
print("Qini AUC:", qini)

# uplift / y / treatment を1つのDataFrameにまとめる
df_u = pd.DataFrame({
    "y_true": y_test,
    "uplift": uplift_scores,
    "treatment": y_test_treatlest,
})

#. upliftが高い順に並べ替え
df_u = df_u.sort_values("uplift").reset_index(drop=True)

#. パーセンタイル区分（ここでは10分割）
n_bins = 10
df_u["percentile"] = pd.qcut(
    df_u.index,
    q=n_bins,
    labels=False
)

#. 各バケットごとに、treatment/control のCV率と差分（uplift）を計算
summary = (
    df_u
    .groupby(["percentile", "treatment"])["y_true"]
    .mean()
    .unstack("treatment")
    .rename(columns={0: "control", 1: "treated"})
)

#. パーセンタイルごとの uplift（treated - control）
summary["uplift"] = summary["treated"] - summary["control"]

#. グラフ用に、上位（高uplift側）から並べ替え
summary_sorted = summary.sort_index(ascending=False)

plt.figure(figsize=(8, 4))
plt.bar(
    summary_sorted.index.astype(str),
    summary_sorted["uplift"]
)
plt.xlabel("Uplift Score Percentile (High → Low)")
plt.ylabel("Incremental Visit Rate (T - C)")
plt.title("Uplift by Percentile (Custom Implementation)")
plt.tight_layout()
plt.show()

#. モデルの保存
joblib.dump(treat_model, "models/hillstrom_visit_uplift_treatment_womens.pkl")
joblib.dump(control_model, "models/hillstrom_visit_uplift_control_womens.pkl")

df_u.to_csv("df_u.csv", index=False)
# %%

# %%

# %%

# %%
