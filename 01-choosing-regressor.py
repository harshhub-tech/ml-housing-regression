#wcv=without cross validation
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score
#1.reading
df=pd.read_csv("housing.csv")
df['income_cat']=pd.cut(df["median_income"],bins=[0,1.5,3,4.5,6,np.inf],labels=[1,2,3,4,5])

#2.split
split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=43)
for train,test in split.split(df,df["income_cat"]):
    strata_train=df.loc[train].drop("income_cat",axis=1)    
    strata_test=df.loc[test].drop("income_cat",axis=1)

housing=strata_train
feature=housing.drop("median_house_value",axis=1)
label=housing["median_house_value"].copy()

#3.seprate numerical and categorical data
num_att=feature.drop("ocean_proximity",axis=1).columns.tolist()
cat_att=["ocean_proximity"] #column transfer take column name 

#4.pipepline
num_pipeline=Pipeline([
    ("impute",SimpleImputer(strategy="median")),
    ("scaling",StandardScaler())
])

cat_pipeline=Pipeline([
    ("ohe",OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline=ColumnTransformer([
    ("num",num_pipeline,num_att),
    ("cat",cat_pipeline,cat_att)
])

#5.transform data
housing_prepared=full_pipeline.fit_transform(feature)
print(f"\nshape of Transformed data:{housing_prepared.shape}\n")

#6. appyling model
#.linear regreesor
lin_reg=LinearRegression()
lin_reg=lin_reg.fit(housing_prepared,label)
lin_predict=lin_reg.predict(housing_prepared)
wcv_lin_rmse=root_mean_squared_error(label,lin_predict)
lin_rmse=-cross_val_score(lin_reg,housing_prepared,label,scoring="neg_root_mean_squared_error",cv=10)
print(f"root mean square error wcv for linear regressor is:{wcv_lin_rmse}")
print(f"cross validation linear regreesor data:\n{pd.Series(lin_rmse).describe()}\n\n")
#. decison tree
# Training RMSE only shows how well the model fits the training data. 
# It does not tell us how well it will perform on unseen data. 
# In fact, the Decision Tree and Random Forest may overfit, leading to very low training error but poor generalization.

# Cross-Validation: A Better Evaluation Strategy
# Cross-validation helps us evaluate how a model generalizes to new data without needing to touch the test set.

#  What is Cross-Validation?
#  Instead of training the model once and evaluating on a holdout set
#  k-fold cross-validation splits the training data into k folds (typically 10)
#  trains the model on k-1 folds, and validates it on the remaining fold
#  This process repeats k times.
#  cv can give high rmse but it's more efficent for unseen folds

tree_reg=DecisionTreeRegressor()
tree_reg=tree_reg.fit(housing_prepared,label)
tree_predict=tree_reg.predict(housing_prepared)
wcv_tree_rmse=root_mean_squared_error(tree_predict,label)  #this give 0 error due to overfitting
tree_rmse=-cross_val_score(tree_reg,housing_prepared,label,scoring="neg_root_mean_squared_error",cv=10)
print(f"root mean square error wcv for decision tree regreesor is:{wcv_tree_rmse}")
print(f"cross validation decision tree regreesor data:\n{pd.Series(tree_rmse).describe()}\n\n")

#. random forest regresor
forest_reg=RandomForestRegressor()
forest_reg.fit(housing_prepared,label)
forest_predict=forest_reg.predict(housing_prepared)
wcv_forest_rmse=root_mean_squared_error(forest_predict,label)
forest_rmse=-cross_val_score(forest_reg,housing_prepared,label,scoring="neg_root_mean_squared_error",cv=10)
print(f"root mean square error wcv for forest regressor is:{wcv_forest_rmse}")
print(f"cross validation forest regreesor data:\n{pd.Series(forest_rmse).describe()}\n\n")

# output
# shape of Transformed data:(16512, 13)
# root mean square error wcv for linear regressor is:68577.79335646481
# cross validation linear regreesor data:
# count       10.000000
# mean     68788.941462
# std       2414.912376
# min      65228.133498
# 25%      67402.185043
# 50%      68754.583721
# 75%      69737.302418
# max      73905.700455
# dtype: float64


# root mean square error wcv for decision tree regreesor is:0.0
# cross validation decision tree regreesor data:
# count       10.000000
# mean     68910.663150
# std       1554.781929
# min      65948.530872
# 25%      67928.372297
# 50%      69218.291207
# 75%      69449.239261
# max      71429.005485
# dtype: float64


# root mean square error wcv for forest regressor is:18359.351654343704
# cross validation forest regreesor data:
# count       10.000000
# mean     49211.935446
# std       1697.322308
# min      46102.394528
# 25%      48755.080886
# 50%      49208.558669
# 75%      50598.698286
# max      51425.059704
# dtype: float64