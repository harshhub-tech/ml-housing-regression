import pandas as pd

from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

df=pd.read_csv("output.csv")
df2=pd.read_csv("input.csv")
inp=df2["median_house_value"]
op=df["median_house_value"]
# count=0
# for i in range(len(df)):
#     if inp.iloc[i]==op.iloc[i]:
#         count+=1
# acc=count*100/len(df)
# print(acc)
# output acc=0.629844 cause it check even floating numbers therefor 
# for regression we use RMSE or MSE
from sklearn.metrics import root_mean_squared_error
rmse=root_mean_squared_error(op,inp)
print(rmse)