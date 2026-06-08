# %%
# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score

import random

# %%
# Load datasets - co2 is the global emissions dataset and renewable is uk renewable energy dataset
co2 = pd.read_csv('....csv')  
renewable = pd.read_csv('....csv')  
print('CO2Emissions:' , co2.shape, ', Renewable:' , renewable.shape)

# %%
# Filter co2 based on Country and 'Total' columns
co2 = co2[(co2['Country'] == 'United Kingdom')][['Year', 'Total']].copy()
print(co2.shape)

# %%
# Rename 'Total' column to TotalCO2Emissions
co2 = co2.rename(columns={'Total': 'TotalCO2Emissions'})

# %%
# Merge the datasets co2 and renewable on 'Year'. Merged dataset is called merged_data.
merged_data = pd.merge(co2, renewable, on='Year', how='inner')

# %%
# Save merged_data to a new CSV file
merged_data.to_csv('....csv', index=False)

# %%
# Obtain information about the datatypes and count of non-null values
merged_data.info(memory_usage='deep')

# %%
# Check for missing/null values  in the merged_data
merged_data.isna().any()
mask=list(merged_data.isna().any())
print('There are',len(merged_data.columns[mask]), 'columns with null values in the train dataset.')

# %%
# Check for columns with only one unique value
constant_cols=merged_data.columns[merged_data.nunique() == 1]
print(constant_cols)

# %%
# Drop constant columns from merged_data
merged_data=merged_data.drop(columns=constant_cols)

# %%
# Calculate the correlation matrix of all columns excluding the first one in your merged_data dataframe
dfCorr=merged_data.iloc[:,1:].corr()
dfCorr_sort=dfCorr['TotalCO2Emissions'].sort_values(ascending=False)
cols=dfCorr_sort.index
CorrMatrixNew = merged_data[cols].corr()
plt.figure(figsize=(12,8))
sns.heatmap(CorrMatrixNew, cmap='binary', annot=True)

# %%
# From the merged_data dataframe, drop the columns 'TotalCO2Emissions' and 'Year' to form the feature matrix 'X' 
# The 'X' matrix now contains the features that will be used to predict 'TotalCO2Emissions'
X = merged_data.drop(columns=['TotalCO2Emissions', 'Year'])

# Extract the 'TotalCO2Emissions' column from the merged_data dataframe to form the target vector 'y' 
# The 'y' vector now contains the values that we want to predict, which are the 'TotalCO2Emissions'
y = merged_data['TotalCO2Emissions']

# %%
# View the descriptive statistics for the variables in merged_data except Year
merged_data.drop(columns=['Year']).describe().applymap("{0:.3f}".format).T







# %% 
####### Implementing SVR with All Features

# %%
# Create a scaler object
sc = StandardScaler()

# Create SVR model
svr = SVR()

# Define the parameter grid for GridSearchCV
param_grid = {
    'svr__kernel': ['linear', 'poly', 'rbf', 'sigmoid'],
    'svr__C': [1, 10, 100, 1e3],
    'svr__gamma': [0.1, 1, 10],
    'svr__epsilon': [0.1, 0.2, 0.5, 1.0]
}

# Create a pipeline
pipeline = make_pipeline(sc, svr)

# Create the GridSearchCV object
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='neg_mean_squared_error')

# Create KFold cross-validation object
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Define scores list
scores = []
rmses = []
r2_scores = []
maes =[]
mapes =[]
predictions = []
truths = []

# Define a dataframe to store the metrics and parameters for each fold
results_df = []

# Loop over the folds
for i, (train_index, test_index) in enumerate(cv.split(X)):
    # Split the data
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # Fit the GridSearchCV object on the training data
    grid_search.fit(X_train, y_train)
    
    # Get the best model and its parameters from grid search
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    # Extract the parameters from the best_params dictionary
    kernel = best_params['svr__kernel']
    C = best_params['svr__C']
    gamma = best_params['svr__gamma']
    epsilon = best_params['svr__epsilon']

    # Predict on the test data using the best model
    y_pred = best_model.predict(X_test)

    # Calculate the score on the test set
    score = best_model.score(X_test, y_test)
    scores.append(score)

    # Calculate RMSE on the test set
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    rmses.append(rmse)

    # Calculate R^2 on the test set
    r2 = r2_score(y_test, y_pred)
    r2_scores.append(r2)

    # Calculate MAE on the test set
    mae = mean_absolute_error(y_test, y_pred)
    maes.append(mae)

    # Calculate MAPE on the test set
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    mapes.append(mape)

    # Append the metrics for this fold to the dataframe
    results_df.append({'Fold': i+1,  'RMSE': rmse, 'R^2': r2, 'MAE' : mae, 'MAPE': mape,
                                    'Kernel': kernel, 'C': C, 'Gamma': gamma, 'Epsilon': epsilon})

results_df = pd.DataFrame(results_df)

# Print the best parameters
print("Best Parameters:", grid_search.best_params_)

# Print the dataframe
print(results_df)


# %%
# From the 'results_df' dataframe, select the columns 'RMSE', 'R^2', 'MAPE', and 'MAE' 
# and calculate the mean of these columns
results_df[['RMSE', 'R^2', 'MAPE', 'MAE']].mean()








# %% 
######## Implementing SVR with Simulated Annealing



# %%
# The function 'run_model_calculate_score' is defined with two parameters: X and y.
# 'X' is expected to be a DataFrame containing the feature matrix for the predictive model.
# 'y' is expected to be a Series containing the target variable for the predictive model.
# The function is designed to run an SVR model on the provided data,
# perform cross-validation with a 5-fold split, calculate four performance metrics (RMSE, MAPE, R^2, and MAE),
# and then return the mean of these metrics across the folds.
def run_model_calculate_score(X, y):

    # Create a scaler object
    sc = StandardScaler()

    # Create SVR model with desired parameters
    svr = SVR(C=1, kernel='linear', gamma=0.1, epsilon=1.0)

    # Create KFold cross-validation object
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # Define lists to store scores and predictions
    rmses = []
    r2_scores = []
    maes = []
    mapes = []

    # Loop over the folds
    for train_index, test_index in cv.split(X):
        # Split the data
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        # Scale the data
        X_train_scaled = sc.fit_transform(X_train)
        X_test_scaled = sc.transform(X_test)

        # Fit the SVR model on the training data
        svr.fit(X_train_scaled, y_train)

        # Predict on the test data
        y_pred = svr.predict(X_test_scaled)

        # Calculate RMSE on the test set
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        rmses.append(rmse)

        # Calculate R^2 on the test set
        r2 = r2_score(y_test, y_pred)
        r2_scores.append(r2)

        # Calculate MAE on the test set
        mae = mean_absolute_error(y_test, y_pred)
        maes.append(mae)

        # Calculate MAPE on the test set
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        mapes.append(mape)

    # Calculate the mean scores
    rmse_mean = np.mean(rmses)
    r2_mean = np.mean(r2_scores)
    mae_mean = np.mean(maes)
    mape_mean = np.mean(mapes)

    return rmse_mean, mape_mean, r2_mean, mae_mean 






# %%
# The function 'calculate_initial_temperature' is defined with two mandatory parameters: X and y, and one optional parameter: n_samples.
# 'X' is expected to be a DataFrame containing the feature matrix for the predictive model.
# 'y' is expected to be a Series containing the target variable for the predictive model.
# 'n_samples' is an optional integer parameter that defines the number of sample pairs of solutions to generate for the initial temperature calculation. 
# The default value is set to 10.
# The purpose of this function is to determine a suitable initial temperature for the simulated annealing algorithm, using the Metropolis criterion.
# It calculates the RMSE of random subsets of features a number of times, and uses the average difference to calculate the initial temperature.
# The function returns the calculated initial temperature (T_max).
def calculate_initial_temperature(X, y, n_samples=10):
    # Calculate the score for a number of pairs of solutions
    differences = []
    for _ in range(n_samples):
        # Choose two random subsets of features
        subset1 = set(random.sample(list(X.columns), round(0.5 * len(X.columns))))
        subset2 = set(random.sample(list(X.columns), round(0.5 * len(X.columns))))
        # Calculate the scores for these subsets
        score1, mape, r2, mae = run_model_calculate_score(X.loc[:, list(subset1)], y)
        score2, mape, r2, mae = run_model_calculate_score(X.loc[:, list(subset2)], y)
        # Store the absolute difference in scores
        differences.append(abs(score1 - score2))
    # Calculate the average difference
    avg_diff = np.mean(differences)
    # Use the Metropolis criterion to calculate the initial temperature
    T_max = -avg_diff / np.log(0.5)
    return T_max

# %%
T_max = calculate_initial_temperature(X, y)








# %%
# The function 'handle_move' is defined with three parameters: feature_set, current_subset, and move.
# 'feature_set' is a set containing all available features for the predictive model.
# 'current_subset' is a set representing the current subset of features in use.
# 'move' is a string parameter indicating the type of operation ('Add', 'Replace', 'Remove') to perform on the current_subset of features.
# The function modifies the current_subset based on the provided move:
# - 'Add': A feature that is not currently in the subset is added.
# - 'Replace': A feature currently in the subset is removed and replaced by a feature not in the subset.
# - 'Remove': A feature currently in the subset is removed.
# It returns the modified subset of features.
def handle_move(feature_set, current_subset, move):
    pending_cols = feature_set.difference(current_subset) 
    new_subset = current_subset.copy()   

    if move == 'Add':        
        new_subset.add(random.choice(list(pending_cols)))
    elif move == 'Replace': 
        new_subset.remove(random.choice(list(current_subset)))
        new_subset.add(random.choice(list(pending_cols)))
    else:
        new_subset.remove(random.choice(list(current_subset)))

    return new_subset





# %%
# This function performs a Simulated Annealing optimization procedure to select the best subset of features for the given dataset.
# 'X' and 'y' are the input features and target variable respectively.
# 'max_iteration' is the maximum number of iterations the algorithm should perform.
# 'T_max' and 'T_min' are the initial and final temperatures for the annealing schedule.
# 'alpha' is the rate at which the temperature is reduced in each iteration (cooling rate).

def simulated_annealing(X, y, max_iteration, T_max, T_min, alpha):
    
    # Initialize lists to store the values of each performance metric across all iterations.
    all_rmse=[]
    all_mape=[]
    all_r2=[]
    all_mae=[]

    # Initialize the best metric values.
    best_mape = float('inf')
    best_mae = float('inf')
    best_r2 = float('-inf')
    
    # Define the columns for the dataframe that will store the results of each iteration.
    columns = ['Iteration', 'Feature Count', 'Features Subset', 'Metric', 'Best Metric', 'MAPE', 'R2','MAE']
    results = pd.DataFrame(index=range(max_iteration), columns=columns)

    # Create a set of all features.
    feature_set = set(np.arange(len(X.columns)))

    # Generate initial solution - random subset of features
    current_subset = set(random.sample(list(feature_set), round(0.5 * len(feature_set))))
    X_current = X.iloc[:, list(current_subset)]
    prev_metric, mape, r2, mae =run_model_calculate_score(X_current, y)
    best_metric=prev_metric
    all_rmse.append(best_metric)

    # Iterate over the maximum number of iterations
    for i in range(max_iteration):
        # Terminate the process if the temperature drops below the minimum temperature.
        if T_max < T_min:
            print(f'Temperature {T_max} below threshold. Termination condition met')
            break

        # Adjust the current subset of features based on the size of the current subset.
        if len(current_subset) == len(feature_set):  # if the current subset contains all features
            new_subset = handle_move(feature_set, current_subset, 'Remove') # remove a feature
        elif len(current_subset) == 2: # if the current subset only contains 2 features
            new_subset = handle_move(feature_set, current_subset, random.choice(['Add', 'Replace'])) # add or replace a feature
        else: # if the current subset contains a number of features between 2 and the total number of features
            new_subset = handle_move(feature_set, current_subset, random.choice(['Add', 'Replace', 'Remove'])) # add, replace, or remove a feature

        # Calculate the metric for the new subset of features.
        X_new = X.iloc[:, list(new_subset)]
        metric, mape, r2, mae  = run_model_calculate_score(X_new, y)
        all_mape.append(mape)
        all_r2.append(r2)
        all_mae.append(mae)


        # If the metric for the new subset is better than that for the previous subset, accept the new subset and update the metric values.
        if metric < prev_metric:
            accept_prob, rnd = '-', '-'
            prev_metric = metric
            current_subset = new_subset.copy()
            
            
            if metric < best_metric:
                best_metric = metric
                best_subset = new_subset.copy()
                all_rmse.append(best_metric)
                best_mape = mape
                best_mae = mae
                best_r2 = r2

        # If the metric for the new subset is worse than that for the previous subset, accept or reject the new subset based on the Metropolis criterion.        
        else:
            rnd = np.random.uniform()
            diff = metric - prev_metric
            accept_prob = np.exp(-1 * (diff**2) / T_max) #squaring the difference will have a more significant impact in reducing the accept_prob 

            if rnd < accept_prob:
                #worse performance but accepted
                prev_metric = metric
                current_subset = new_subset.copy()
                all_rmse.append(prev_metric)
            else:
                #worse performance but rejected
                all_rmse.append(all_rmse[-1])
            
        # Record the details of this iteration.
        results.loc[i, 'Iteration'] = i+1
        results.loc[i, 'Feature Count'] = len(current_subset)
        results.loc[i, 'Features Subset'] = sorted(current_subset)
        results.loc[i, 'Metric'] = metric
        results.loc[i, 'Best Metric'] = best_metric
        results.loc[i, 'MAPE'] = best_mape
        results.loc[i, 'R2'] = best_r2
        results.loc[i, 'MAE'] = best_mae

        # Reduce the temperature.
        T_max = alpha * T_max
   
    return results






# %%
# Run the simulated annealing function with the specified parameters. 
# This will iterate 20,000 times, with an initial temperature of 11, a minimum temperature of 0.0005, and a cooling rate of 0.9996.
# This function will return a DataFrame that contains details of each iteration: the current iteration, the number of features in the current subset, 
# the current subset of features, the metric of the current subset, the best metric so far, and the Mean Absolute Percentage Error (MAPE), R^2, and 
# Mean Absolute Error (MAE) of the model with the best metric so far.
results = simulated_annealing(X, y, 20000, 11, 0.0005, 0.9996) 

# %%
# Sort the DataFrame by the 'Best Metric' column in ascending order. This means that the rows with the lowest (best) metric values will be at the top.
results.sort_values(by='Best Metric', ascending=True)


# %%
# Get the first (best) subset of features from the sorted DataFrame. 'iloc[0]' gets the first row, and 'Features Subset' gets the value in the 
# 'Features Subset' column of that row, which is the subset of features. These features are then used to index into the original list of features 'X.columns' 
# to get the actual names of the selected features, not just their indices.
selected = X.columns[results.sort_values(by='Best Metric', ascending=True)['Features Subset'].iloc[0]]
# 'selected' now contains the names of the features in the best subset found by the simulated annealing process.
selected



