import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression , LogisticRegression
from sklearn.metrics import  (accuracy_score , recall_score , f1_score , classification_report ,confusion_matrix , mean_absolute_error , mean_squared_error , r2_score)
from matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
df=pd.read_csv("file.csv")
df.head()
df.info()
df.describe()
df.isnull().sum()
df.fillna(0)
#from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x ,y ,test_size=0.2 ,random_state=42 )
#from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

#logisticRegression
model=logisticRegression()
model.fit(x_train,y_train)

#from sklearn.tree import DecisionTreeClassifier
model=DecisionTreeClassifier()
model.fit(x_train,y_train)

#from sklearn.ensemble import RandomForestClassifier
model =RandomForestClassifier()
model.fit(x_train ,y_train)

#predicit
y_pred=model.predict(x_test)
#from sklearn.metrics import  (accuracy_score , recall_score , f1_score , classification_report ,confusion_matrix , mean_absolute_error , mean_squared_error , r2_score)
accuracy_score = accuracy_score(y_test ,y_pred)
recall_score = recall_score(y_test,y_pred)
f1_score = f1_score(y_test,y_pred)
mean_absolute_error=mean_absolute_error(y_test,y_pred)
mean_squared_error=mean_squared_error(y_test,y_pred)
r2_score=r2_score(y_test,y_pred)

## Residuals vs Predicted values
train_residuals = y_train - y_pred#القيمه الحقيقيه- القيمه المتوقعه
test_residuals = y_test - y_pred 

#import seaborn as sns
sns.heatmap(df.corr(), annot=True)
plt.show()

#from sklearn.metrics import confusion matric 
sns.heatmap(confusion_matrix(y_test,y_pred),annot=True,alpha=0.7)
plt.show()
sns.scatterplot(x=df["feature"],y=df["target"])
























