from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline , Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
#1. load dataset
import pandas as pd
import numpy as np

df = pd.read_csv('housing.csv')
housing = df.copy()
#2.creating a test set

housing['income_cat'] = pd.cut(housing['median_income'],
                               bins =[0.0,1.5,3.0,4.5,6.0,np.inf], 
                               labels =[1,2,3,4,5])


split = StratifiedShuffleSplit(n_splits=1 ,test_size=0.2,random_state=42)

for train_index , test_index in split.split(housing , housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat' , axis=1)
    strat_test_set = housing.loc[test_index].drop('income_cat' , axis=1)


#we will work on the copy of training data
housing = strat_train_set.copy()

#sepereate the features and labels
housing_labels = housing['median_house_value'].copy()
housing = housing.drop('median_house_value' , axis=1)

print(housing , housing_labels)


#4 making the list and separte num and cat cols

num_attribs = housing.drop('ocean_proximity', axis=1).columns.tolist()
cat_attribs = ['ocean_proximity']


#letsb make the piple line for the numerical cols
#form num cols
trf1 = Pipeline([
    ('imputer' ,SimpleImputer(strategy='median') ),
    ('scaler' , StandardScaler())
])



#for cat cols
trf2 = Pipeline([
    ('ohe' , OneHotEncoder(sparse_output=False , handle_unknown='ignore'))
])

#constructing the full pipeliune

full_pipeline = ColumnTransformer([
    ('num' , trf1 , num_attribs),
    ('cat' , trf2 , cat_attribs),
])

#6. transform the data

housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared.shape)



#7  Training the model

#linearRegression Model
# lr = LinearRegression()
# lr = lr.fit(housing_prepared , housing_labels)
# lr_pred = lr.predict(housing_prepared)
# lr_rmse = root_mean_squared_error(housing_labels , lr_pred)


# print(f'The rmse of linear regression is : {lr_rmse}')




# #Decision Tree Model
# dt = DecisionTreeRegressor()
# dt = dt.fit(housing_prepared , housing_labels)
# dt_pred = lr.predict(housing_prepared)
# dt_rmse = root_mean_squared_error(housing_labels , dt_pred)


# print(f'The rmse of lDecision Tree Regressor is : {dt_rmse}')


#Random Forest Model
rf = RandomForestRegressor()
rf = rf.fit(housing_prepared , housing_labels)
rf_pred =rf.predict(housing_prepared)
rf_rmse = root_mean_squared_error(housing_labels , rf_pred)
print(r2_score(housing_labels , rf_pred))


print(f'The rmse of Random Forest Regressor is : {rf_rmse}')