from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor

def get_model(modelo_nombre, random_state, tipo_target):
    es_regresion = "regresion" in tipo_target

    if modelo_nombre == "LogisticRegression":
        return Ridge(random_state=random_state) if es_regresion else LogisticRegression(random_state=random_state, max_iter=2000)
        
    elif modelo_nombre == "KNN":
        return KNeighborsRegressor(n_jobs=-1) if es_regresion else KNeighborsClassifier(n_jobs=-1)
        
    elif modelo_nombre == "SVM":
        return SVR(max_iter=5000) if es_regresion else SVC(random_state=random_state, max_iter=5000)
        
    elif modelo_nombre == "RandomForest":
        return RandomForestRegressor(random_state=random_state, n_jobs=-1) if es_regresion else RandomForestClassifier(random_state=random_state, n_jobs=-1)
        
    elif modelo_nombre == "GradientBoosting":
        return GradientBoostingRegressor(random_state=random_state) if es_regresion else GradientBoostingClassifier(random_state=random_state)
        
    else:
        raise ValueError(f"Modelo no reconocido: {modelo_nombre}")