"""Learning demo: synthetic customer data, EDA, preprocessing and classification."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

OUT = Path(__file__).resolve().parent
RNG = np.random.default_rng(31)
# DEMO: generated data, not real customers. Target is constructed from a purchasing score.
n = 270
age = RNG.integers(19, 67, n)
income = RNG.integers(22000, 125000, n)
visits = RNG.integers(1, 18, n)
basket = np.round(RNG.uniform(20, 340, n), 2)
discount = RNG.choice(['Low','Medium','High'], n)
online = np.round(RNG.uniform(0.05, 0.95, n), 2)
score = .0009 * income + 2.5 * visits + .18 * basket + 22 * online + RNG.normal(0, 17, n)
q1, q2 = np.quantile(score,[1/3, 2/3])
category = np.where(score < q1, 'Low', np.where(score < q2,'Medium','High'))
raw = pd.DataFrame({'Age':age,'Annual_Income':income,'Visits_Per_Month':visits,'Average_Basket_Value':basket,'Discount_Usage':discount,'Online_Share':online,'Spending_Category':category})
# Add a few missing values and one duplicate to demonstrate cleaning.
raw.loc[[5,26,77],'Average_Basket_Value'] = np.nan
raw.loc[[14,99],'Discount_Usage'] = np.nan
raw = pd.concat([raw,raw.iloc[[3]]],ignore_index=True)
raw.to_csv(OUT/'customer_data_raw.csv',index=False)
clean = raw.drop_duplicates().copy()
clean['Average_Basket_Value'] = clean['Average_Basket_Value'].fillna(clean['Average_Basket_Value'].median())
clean['Discount_Usage'] = clean['Discount_Usage'].fillna(clean['Discount_Usage'].mode()[0])
clean.to_csv(OUT/'customer_data_cleaned.csv',index=False)
print('Raw shape:',raw.shape,'Clean shape:',clean.shape)
print('Missing values after cleaning:',int(clean.isna().sum().sum()))
print('Class counts:',clean['Spending_Category'].value_counts().to_dict())
sns.set_theme(style='whitegrid')
# Exactly five distinct meaningful charts
plt.figure(figsize=(7,4)); sns.countplot(data=clean,x='Spending_Category',order=['Low','Medium','High'],color='steelblue'); plt.title('Spending category distribution'); plt.tight_layout(); plt.savefig(OUT/'01_category_distribution.png',dpi=150);plt.close()
plt.figure(figsize=(7,4)); sns.histplot(data=clean,x='Annual_Income',bins=18,color='steelblue');plt.title('Annual income distribution');plt.tight_layout();plt.savefig(OUT/'02_income_histogram.png',dpi=150);plt.close()
plt.figure(figsize=(7,4)); sns.boxplot(data=clean,x='Spending_Category',y='Average_Basket_Value',order=['Low','Medium','High'],color='skyblue');plt.title('Basket value by category');plt.tight_layout();plt.savefig(OUT/'03_basket_boxplot.png',dpi=150);plt.close()
plt.figure(figsize=(7,4)); sns.scatterplot(data=clean,x='Annual_Income',y='Average_Basket_Value',hue='Spending_Category',alpha=.75,palette='deep');plt.title('Income vs basket value');plt.tight_layout();plt.savefig(OUT/'04_income_vs_basket.png',dpi=150);plt.close()
plt.figure(figsize=(7,4)); sns.heatmap(clean.select_dtypes(include='number').corr(),annot=True,fmt='.2f',cmap='coolwarm',vmin=-1,vmax=1);plt.title('Numeric feature correlations');plt.tight_layout();plt.savefig(OUT/'05_correlation_heatmap.png',dpi=150);plt.close()
features=['Age','Annual_Income','Visits_Per_Month','Average_Basket_Value','Discount_Usage','Online_Share']
X=clean[features]; y=clean['Spending_Category']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
num=[x for x in features if x!='Discount_Usage'];cat=['Discount_Usage']
prep=ColumnTransformer([('numeric',Pipeline([('fill',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('categorical',OneHotEncoder(handle_unknown='ignore'),cat)])
models={'Logistic Regression': LogisticRegression(max_iter=1500,random_state=42),'Decision Tree': DecisionTreeClassifier(max_depth=5,min_samples_leaf=5,random_state=42)}
results=[]; pipelines={}
for name,estimator in models.items():
    pipe=Pipeline([('prepare',prep),('model',estimator)])
    pipe.fit(X_train,y_train); pred=pipe.predict(X_test)
    p,r,f,_=precision_recall_fscore_support(y_test,pred,average='macro',zero_division=0)
    results.append({'Model':name,'Accuracy':accuracy_score(y_test,pred),'Precision_macro':p,'Recall_macro':r,'F1_macro':f})
    pipelines[name]=pipe
    print('\n'+name+'\n'+classification_report(y_test,pred,zero_division=0))
metrics=pd.DataFrame(results).sort_values('F1_macro',ascending=False)
metrics.to_csv(OUT/'model_comparison.csv',index=False)
best_name=metrics.iloc[0]['Model'];best=pipelines[best_name]
labels=['Low','Medium','High']
cm=confusion_matrix(y_test,best.predict(X_test),labels=labels)
plt.figure(figsize=(6,4));sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=labels,yticklabels=labels);plt.xlabel('Predicted');plt.ylabel('Actual');plt.title('Confusion matrix: '+best_name);plt.tight_layout();plt.savefig(OUT/'06_confusion_matrix.png',dpi=150);plt.close()
importance=pd.DataFrame({'Feature':best.named_steps['prepare'].get_feature_names_out()})
if best_name=='Decision Tree':
    importance['Influence']=best.named_steps['model'].feature_importances_
else:
    importance['Influence']=np.mean(np.abs(best.named_steps['model'].coef_),axis=0)
importance.sort_values('Influence',ascending=False).to_csv(OUT/'feature_importance.csv',index=False)
example=pd.DataFrame([{'Age':32,'Annual_Income':65000,'Visits_Per_Month':8,'Average_Basket_Value':145,'Discount_Usage':'Medium','Online_Share':0.5}])
def predict_customer(customer):
    """Accept a DataFrame with the six documented inputs."""
    return str(best.predict(customer[features])[0])
print('Model comparison:\n',metrics.to_string(index=False))
print('Example prediction:',predict_customer(example))
print('Note: artificial targets are generated for demonstration, not validated studies of actual spending.')
