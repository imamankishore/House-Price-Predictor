# import os
# import joblib

# import pandas as pd
# import numpy as np
# from sklearn.model_selection import StratifiedShuffleSplit
# from sklearn.pipeline import make_pipeline , Pipeline
# from sklearn.compose import ColumnTransformer
# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler , OneHotEncoder
# from sklearn.linear_model import LinearRegression
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.metrics import root_mean_squared_error


# MODEL_FILE = 'model.pkl'
# PIPELINE_FILE = 'pipeline.pkl'


# def build_pipleine(num_attribs , cat_attribs):
#     trf1 = Pipeline([
#         ('imputer' ,SimpleImputer(strategy='median') ),
#         ('scaler' , StandardScaler())
#     ])



# #for cat cols
#     trf2 = Pipeline([
#         ('ohe' , OneHotEncoder(sparse_output=False , handle_unknown='ignore'))
#     ])

# #constructing the full pipeliune

#     full_pipeline = ColumnTransformer([
#         ('num' , trf1 , num_attribs),
#         ('cat' , trf2 , cat_attribs),
#     ])

#     return full_pipeline



# if not os.path.exists(MODEL_FILE):
#     df = pd.read_csv('housing.csv')
#     housing = df.copy()
#     #2.creating a test set

#     housing['income_cat'] = pd.cut(housing['median_income'],
#                                 bins =[0.0,1.5,3.0,4.5,6.0,np.inf], 
#                                 labels =[1,2,3,4,5])


#     split = StratifiedShuffleSplit(n_splits=1 ,test_size=0.2,random_state=42)

#     for train_index , test_index in split.split(housing , housing['income_cat']):
        
#         housing.loc[test_index].drop('income_cat' , axis=1).to_csv('input.csv' , 
#                                                                    index=False)
        
        
#         housing = housing.loc[train_index].drop('income_cat' , axis=1)

#     housing_labels = housing['median_house_value'].copy()
#     housing_features = housing.drop('median_house_value' , axis=1)


#     num_attribs = housing_features.drop('ocean_proximity', axis=1).columns.tolist()
#     cat_attribs = ['ocean_proximity']



#     pipeline = build_pipleine(num_attribs , cat_attribs)
#     housing_prepared = pipeline.fit_transform(housing_features)

#     model = RandomForestRegressor(random_state=42)
#     model.fit(housing_prepared , housing_labels)

#     joblib.dump(model,MODEL_FILE)
#     joblib.dump(pipeline, PIPELINE_FILE)

#     print('model is trained')



# else: 
#     #lets do interference
#     model = joblib.load(MODEL_FILE)
#     pipeline = joblib.load(PIPELINE_FILE)

#     input_data = pd.read_csv('input.csv')
#     transformed_input = pipeline.transform(input_data)

#     predictions = model.predict(transformed_input)
#     input_data['median_house_value'] = predictions

#     input_data.to_csv('output.csv' , index=False)

#     print('inference is complete, result daved to output.csv ')







import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # TRAINING PHASE
    if not os.path.exists("housing.csv"):
        raise FileNotFoundError("Training file 'housing.csv' not found!")

    housing = pd.read_csv("housing.csv")
    housing['income_cat'] = pd.cut(housing["median_income"], 
                                   bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], 
                                   labels=[1, 2, 3, 4, 5])

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in split.split(housing, housing['income_cat']):
        test_set = housing.loc[test_index].drop("income_cat", axis=1)
        test_set.to_csv("input.csv", index=False)  # Save test set as input for inference
        housing = housing.loc[train_index].drop("income_cat", axis=1)

    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)

    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    # Save model and pipeline
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("✅ Model trained and saved.")
else:
    # INFERENCE PHASE
    if not os.path.exists("input.csv"):
        raise FileNotFoundError("Input file 'input.csv' not found!")

    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)

    input_data["median_house_value"] = predictions
    input_data.to_csv("output.csv", index=False)

    print("✅ Inference complete. Results saved to output.csv")
