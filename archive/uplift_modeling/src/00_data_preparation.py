# %%
#. laibrary
import pandas as pd
import numpy as np
from sklift.datasets import fetch_hillstrom
from sklearn.model_selection import train_test_split
import joblib
import os

import matplotlib.pyplot as plt
import seaborn as sns
sns.set()

#. データの読み込み
X, y, treatment = fetch_hillstrom(
    target_col="visit",
    return_X_y_t=True
)

df = X.copy()

#. メールを送らないデータを削除
df["target"] = y
df["treatment_raw"] = treatment  # control / mens / womens
df = df[df["treatment_raw"] != "No E-Mail"]
df.head()

#. 施策対象フラグ作成(今回は男性向けのメッセージを送る対象を1とする)
df["treatment"] = 0
df["treatment"].mask(df["treatment_raw"] == "Mens E-Mail", 1, inplace=True) #. 施策対象の場合は1
df["treatment"].value_counts() #. 確認

#. 基本統計量確認
df.describe(include="all").T

#. モデル作成用に加工
feature_cols = [
  c for c in df.columns
  if c not in ["target", "treatment", "treatment_raw"]
]

#. 前処理(カテゴリ変数への対応)
cat_cols = ["zip_code", "channel"]
num_cols = [c for c in df.columns if c not in cat_cols]

def get_dummied_tf(df):
  dummied_df = pd.get_dummies(
    df[cat_cols], drop_first=True
  )
  print(df.columns)
  feature_vectore_df = df.drop(
    ["history_segment", "zip_code", "channel"], axis=1
  )
  feature_vectore_df = feature_vectore_df.join(dummied_df)
  return feature_vectore_df

df = get_dummied_tf(df)
feature_vector_df = df.drop(["treatment_raw", "target", "treatment"], axis=1)

#. ランダムに学習データと教師データに分割
is_treat_list = list(df["treatment_raw"]=="Mens E-Mail")
is_cv_list = list(df["target"]==1)

#. 分割
train_is_cv_list, test_is_cv_list, train_is_treat_list, test_is_treat_list, train_feature_vector_df, test_feature_vector_df = train_test_split(is_cv_list, is_treat_list, feature_vector_df, test_size=0.5, random_state=42)

train_feature_vector_df = train_feature_vector_df.reset_index(drop=True)
test_feature_vector_df = test_feature_vector_df.reset_index(drop=True)

train_sample_num = len(train_is_cv_list)

treat_is_cv_list = []
treat_feature_vector_list = []
control_is_cv_list = []
control_feature_vector_list = []

for i in range(train_sample_num):
    if train_is_treat_list[i]:
        treat_is_cv_list.append(train_is_cv_list[i])
        treat_feature_vector_list.append(train_feature_vector_df.loc[i])
    else:
        control_is_cv_list.append(train_is_cv_list[i])
        control_feature_vector_list.append(train_feature_vector_df.loc[i])

#. 特徴量のカラム一覧
feature_columns = feature_vector_df.columns

#. 保存
os.makedirs("data", exist_ok=True)

joblib.dump({
    "X_treat_train": treat_feature_vector_list,
    "y_treat_train": treat_is_cv_list,
    "X_control_train":control_feature_vector_list,
    "y_control_train":control_is_cv_list,
    "X_test": test_feature_vector_df,
    "y_test":test_is_cv_list,
    "y_test_treatlist":test_is_treat_list,
    "feature_cols":feature_columns
}, "data/hillstrom_visit_womens_meil.pkl")

print("Saved → data/hillstrom_visit_womens_meil.pkl")

# %%

# %%
