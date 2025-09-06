from sklearn.preprocessing import FunctionTransformer

drop_cols = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']

def binary_cleanup(data):
    data=data.copy()
    data['Gender']=data['Gender'].map({'Male':1, 'Female':0})
    data['OverTime']=data['OverTime'].map({'Yes':1, 'No':0})
    
    existing_cols= [col for col in drop_cols if col in data.columns]

    if existing_cols:
        data= data.drop(columns=existing_cols)

    return data

binary_transformer= FunctionTransformer(binary_cleanup)