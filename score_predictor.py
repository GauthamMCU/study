import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as Lm
mydata = pd.read_csv("study.csv")
x = mydata[["Hours"]]
y = mydata[["score"]]
pt.scatter(x,y)
pt.show()
model = Lm.LinearRegression()
model.fit(x,y)
print(model.predict([[8]]))