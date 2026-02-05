import numpy as np
import pandas as pd

df = pd.read_csv("/Users/pareshrajpurohit/Documents/a.project/credit_scoring.csv")
print(df.head(2))


print(df.isnull().sum())


from sklearn.model_selection import train_test_split

x_train ,x_test, y_train, y_test = train_test_split(df.drop(
columns = ['Marital Status']) , df['Marital Status'], test_size = 0.2)

df = df.drop(columns = ['Credit Utilization Ratio' , 'Payment History' , 'Number of Credit Accounts',
                   'Loan Amount' , 'Interest Rate' , 'Loan Term' , 'Type of Loan' ,'Age'])
print(df.head())

from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer

transformer = ColumnTransformer(transformers=[
    ('tnf1',OrdinalEncoder(categories=[['Male','Female']]),['Gender']) ,

    ('tnf2', OneHotEncoder(sparse_output=False,drop='first'), [ 'Education Level',
                                                               'Employment Status' ])], remainder='passthrough')

print(transformer.fit_transform(x_train).shape)
print(transformer.transform(x_test).shape)