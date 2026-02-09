import os
import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.svm import SVR
from sklearn.feature_selection import RFE
from sklearn import preprocessing as sp
from sklearn.metrics import mean_squared_error, r2_score

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

current_dir = os.path.dirname(os.path.abspath(__file__))
data_folder_path = os.path.join(current_dir, 'data')
file_names = ["data_test.xlsx"]
results_summary = []

for file_name in file_names:
    file_path = os.path.join(data_folder_path, file_name)

    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        continue

    data = pd.read_excel(file_path)

    X = data.iloc[:, 1:-1]
    y = data.iloc[:, -1]

    scaler_X = sp.StandardScaler()
    scaler_y = sp.StandardScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

    svr = SVR(kernel='linear')
    loo = LeaveOneOut()

    feature_range = range(1, X.shape[1] + 1)
    best_score = float('inf')
    best_features = None

    for n_features in feature_range:
        rfe = RFE(estimator=svr, n_features_to_select=n_features, step=1)
        X_reduced = rfe.fit_transform(X_scaled, y_scaled)

        scores = []
        for train_index, test_index in loo.split(X_reduced):
            X_train, X_test = X_reduced[train_index], X_reduced[test_index]
            y_train, y_test = y_scaled[train_index], y_scaled[test_index]

            svr.fit(X_train, y_train)
            y_pred = svr.predict(X_test)
            scores.append(mean_squared_error(y_test, y_pred))

        mean_score = np.mean(scores)

        if mean_score < best_score:
            best_score = mean_score
            best_features = rfe.support_

    selected_feature_indices = np.where(best_features)[0]
    selected_feature_names = [data.columns[i + 1] for i in selected_feature_indices]

    X_selected = X_scaled[:, selected_feature_indices]

    param_grid = {
        'C': np.logspace(-3, 3, 50),
        'epsilon': np.linspace(0.01, 1, 50),
        'kernel': ['linear', 'rbf', 'poly', 'sigmoid']
    }

    grid_search = GridSearchCV(
        estimator=SVR(),
        param_grid=param_grid,
        cv=5,
        scoring='r2',
        verbose=0,
        n_jobs=-1
    )

    grid_search.fit(X_selected, y_scaled)
    best_model = grid_search.best_estimator_

    y_true_train = []
    y_pred_train = []
    y_true_test = []
    y_pred_test = []

    for train_index, test_index in loo.split(X_selected):
        X_train, X_test = X_selected[train_index], X_selected[test_index]
        y_train, y_test = y_scaled[train_index], y_scaled[test_index]

        best_model.fit(X_train, y_train)

        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)

        y_true_train.extend(scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten())
        y_pred_train.extend(scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten())
        y_true_test.append(scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()[0])
        y_pred_test.append(scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()[0])

    y_true_train = np.array(y_true_train)
    y_pred_train = np.array(y_pred_train)
    y_true_test = np.array(y_true_test)
    y_pred_test = np.array(y_pred_test)

    train_r2 = round(r2_score(y_true_train, y_pred_train), 2)
    train_rmse = round(np.sqrt(mean_squared_error(y_true_train, y_pred_train)), 2)

    test_r2 = round(r2_score(y_true_test, y_pred_test), 2)
    test_rmse = round(np.sqrt(mean_squared_error(y_true_test, y_pred_test)), 2)
    test_rpd = round(np.std(y_true_test) / test_rmse, 2)

