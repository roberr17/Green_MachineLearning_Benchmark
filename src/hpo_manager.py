from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV

def get_hpo_optimizer(modelo_base, modelo_nombre, tecnica, tipo_target):
    es_regresion = "regresion" in tipo_target
    metrica_puntuacion = 'neg_mean_squared_error' if es_regresion else 'accuracy'
    
    # Diccionario base
    espacios_busqueda = {
        "KNN": {
            'n_neighbors': [3, 5, 7, 9, 11, 15], 
            'weights': ['uniform', 'distance'],
            'p': [1, 2], 
            'algorithm': ['auto', 'ball_tree', 'kd_tree']
        },
        "SVM": {
            'C': [0.1, 1, 10, 50], 
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        },
        "RandomForest": {
            'n_estimators': [50, 100, 200, 300], 
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2, 4]
        },
        "GradientBoosting": {
            'n_estimators': [50, 100, 200], 
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5],
            'subsample': [0.8, 1.0]
        }
    }
    
    if modelo_nombre == "LogisticRegression":
        if es_regresion:
            espacios_busqueda["LogisticRegression"] = {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
                'solver': ['auto', 'svd', 'cholesky', 'sag']
            }
        else:
            espacios_busqueda["LogisticRegression"] = {
                'C': [0.001, 0.01, 0.1, 1, 10],
                'solver': ['lbfgs', 'saga', 'newton-cg'],
                'fit_intercept': [True, False]
            }

    param_grid = espacios_busqueda[modelo_nombre]
    
    # --- CONFIGURACIÓN DE LOS OPTIMIZADORES ---
    if tecnica == "GridSearch":
        return GridSearchCV(estimator=modelo_base, param_grid=param_grid, cv=3, scoring=metrica_puntuacion, n_jobs=-1)
        
    elif tecnica == "RandomSearch":
        return RandomizedSearchCV(estimator=modelo_base, param_distributions=param_grid, n_iter=15, cv=3, scoring=metrica_puntuacion, n_jobs=-1, random_state=42)
        
    elif tecnica == "HalvingSearch":
        return HalvingGridSearchCV(estimator=modelo_base, param_grid=param_grid, cv=3, factor=3, scoring=metrica_puntuacion, random_state=42, n_jobs=-1)