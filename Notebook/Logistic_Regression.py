# Start with importing necessary libraries

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,confusion_matrix
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# read the datafile

data=pd.read_csv("C:/Users/lokha/OneDrive/Desktop/Diabetes Prediction Project/Dataset/diabetes_1000.csv")
data.head()
data.describe()
data.isnull().sum()

# replacing 0 values and BMI,BP,Glucose,Insuline is not zero

data['BMI']=data['BMI'].replace(0,data['BMI'].mean())
data['BloodPressure']=data['BloodPressure'].replace(0,data['BloodPressure'].mean())
data['Glucose']=data['Glucose'].replace(0,data['Glucose'].mean())
data['Insulin']=data['Insulin'].replace(0,data['Insulin'].mean())
data['SkinThickness']=data['SkinThickness'].replace(0,data['SkinThickness'].mean())

# finding outlier throw graphics

fig,ax=plt.subplots(figsize=(15,10))
sns.boxplot(data=data,width=0.5,ax=ax,fliersize=3)
plt.show()

print(data.head())

# Dividing independent and dependent variables

x=data.drop(columns=['Outcome'])
y=data['Outcome']

# sepreted data train and test split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=0)
print(x_train.shape,x_test.shape)

# standarization

def scaler_standard(x_train,x_test):
    # sacling the data
    scaler=StandardScaler()
    x_tarin_scaled=scaler.fit_transform(x_train)
    x_test_scaled=scaler.transform(x_test)

    # saving the model
    file=open("C:/Users/lokha/OneDrive/Desktop/Diabetes Prediction Project/Model/standarscalar.pkl",'wb')
    pickle.dump(scaler,file)
    file.close()

    return x_tarin_scaled,x_test_scaled

x_train_scaled,x_test_scaled=scaler_standard(x_train,x_test)
print(x_train_scaled)
print(x_test_scaled)

# Model Train

log_reg=LogisticRegression()
log_reg.fit(x_train_scaled,y_train)

#Hyperpairameter Tuning
# Gridecv

warnings.filterwarnings('ignore')
#parameter gride
parameters={'penalty':['l1','l2'],'C':np.logspace(-3,3,7),'solver':['newton_cg','lbfgs','liblinear']}

logreg=LogisticRegression()
clf=GridSearchCV(logreg,param_grid=parameters,scoring='accuracy',cv=10)
clf.fit(x_train_scaled,y_train)

print(clf.best_params_)     # printing best pairameters
print(clf.best_score_)

# prediction

y_pred=clf.predict(x_test_scaled)
print(y_pred)

conf_mat=confusion_matrix(y_test,y_pred)
print(conf_mat)

# confusion matrix sabhi point dekhna
true_positive=conf_mat[0][0]
false_positive=conf_mat[0][1]
false_negetive=conf_mat[1][0]
true_negetive=conf_mat[1][1]

print(true_positive)
print(false_positive)
print(false_negetive)
print(true_negetive)

accuracy=(true_positive+true_negetive)/(true_positive+false_positive+false_negetive+true_negetive)
print(accuracy)

precision=true_positive/(true_positive+false_positive)
print(precision)

recall=true_positive/(true_positive+false_negetive)
print(recall)

F1_score=2*(recall*precision)/(recall+precision)
print(F1_score)


# create and download pickle file

file=open('C:/Users/lokha/OneDrive/Desktop/Diabetes Prediction Project/Model/modelforprediction.pkl','wb')
pickle.dump(log_reg,file)
file.close()



