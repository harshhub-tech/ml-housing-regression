import os
import joblib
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

MODEL_FILE="model.pkl"
PIPELINE_FILE="pipeline.pkl"

def build_pipeline(num_att,cat_att):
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
        return full_pipeline

if not os.path.exists(MODEL_FILE):
    df=pd.read_csv("housing.csv")
    df['income_cat']=pd.cut(df["median_income"],bins=[0,1.5,3,4.5,6,np.inf],labels=[1,2,3,4,5])

    split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=43)
    for train,test in split.split(df,df["income_cat"]):
        strata_train=df.loc[train].drop("income_cat",axis=1)    
        df.loc[test].drop("income_cat",axis=1).to_csv("input.csv",index=False)

    housing=strata_train
    feature=housing.drop("median_house_value",axis=1)
    label=housing["median_house_value"].copy()

    num_att=feature.drop("ocean_proximity",axis=1).columns.tolist()
    cat_att=["ocean_proximity"]

    Pipeline=build_pipeline(num_att,cat_att)
    housing_prepared=Pipeline.fit_transform(feature)
    model=RandomForestRegressor()
    model=model.fit(housing_prepared,label)

    joblib.dump(model,MODEL_FILE)
    joblib.dump(Pipeline,PIPELINE_FILE)
    print("Model trained SUCCESFULLY")

else:
    model=joblib.load(MODEL_FILE)
    Pipeline=joblib.load(PIPELINE_FILE)
    input_data=pd.read_csv("input.csv")
    transformed_input=Pipeline.transform(input_data)
    prediction=model.predict(transformed_input)
    input_data["median_house_value"]=prediction

    
    input_data.to_csv("output.csv", index=False)
    print("Inference complete. Results saved to output.csv")






