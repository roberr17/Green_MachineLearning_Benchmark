import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def load_and_preprocess_completo(filepath, random_state, tipo_target):
    # 1. CARGA DE DATOS
    df = pd.read_csv(filepath, sep=';', decimal=',', thousands='.', encoding='utf-8')
    df = df.dropna(how='all')
    
    # 2. LIMPIEZA INICIAL
    columnas_criticas = ['E_anímico', 'E_físico']
    df = df.dropna(subset=columnas_criticas)
    
    # 3. MAPEADO DE ESCALA LIKERT A NÚMEROS
    mapeo_likert = {
        'Totalmente en desacuerdo': 1.0, 'En desacuerdo': 2.0,
        'Ni de acuerdo ni en desacuerdo': 3.0, 'De acuerdo': 4.0,
        'Totalmente de acuerdo': 5.0
    }
    
    df['G_B_A'] = df['E_anímico'].map(mapeo_likert).fillna(3)
    
    columna_target_real = 'G_B_A' 

    print("\nDistribución desbalanceada:")
    print(df[columna_target_real].value_counts().sort_index())
    
    if "3_clases" in tipo_target:
        def agrupar_3(val):
            if val == 5.0: return 5   
            elif val == 4.0: return 4 
            else: return 0
        y = df[columna_target_real].apply(agrupar_3)
        stratificar = y
        
    elif "5_clases" in tipo_target:
        y = df[columna_target_real].round().astype(int)
        stratificar = y
        
    elif "regresion" in tipo_target:
        y = df[columna_target_real] 
        stratificar = None
    else:
        raise ValueError(f"❌ Tipo de target no reconocido: {tipo_target}")
        
    print(f"\nDistribución de clases final para {tipo_target}:")
    print(y.value_counts().sort_index())  

    # 4. Feature engeneering
    mapeo_si_no = {'Sí': 1, 'No': 0}
    if 'Luces_apagadas' in df.columns: df['Luces_apagadas_num'] = df['Luces_apagadas'].map(mapeo_si_no).fillna(0)
    if 'AACC_enc' in df.columns: df['AACC_enc_num'] = df['AACC_enc'].map(mapeo_si_no).fillna(0)
    if 'Calefacción_enc' in df.columns: df['Calefacción_enc_num'] = df['Calefacción_enc'].map(mapeo_si_no).fillna(0)
    if 'Ventanas_abiertas' in df.columns: df['Ventanas_abiertas_num'] = df['Ventanas_abiertas'].map(mapeo_si_no).fillna(0)

    mapeo_orientacion = {'N': 1, 'S': 2, 'E': 3, 'O': 4, 'NE': 5, 'SE': 6, 'NO': 7, 'SO': 8}
    if 'Orientacion' in df.columns: df['Orientacion_num'] = df['Orientacion'].map(mapeo_orientacion)

    mapeo_franja_horaria = {'09:00:00': 1, '11:00:00': 2, '13:00:00': 3, '15:00:00': 4, '17:00:00': 5, '19:00:00': 6}
    if 'HIC' in df.columns: df['FH'] = df['HIC'].map(mapeo_franja_horaria).fillna(1)
    
    # 5. eliminacion de columnas basura 
    columnas_a_eliminar = [
        'Fecha', 'HIC', 'HFC', 'Aula', 'Grupo', 'Grados', 'Mota', 'Puesto',
        'Orientacion', 'Luces_apagadas', 'AACC_enc', 'Calefacción_enc', 'Ventanas_abiertas',
        'E_anímico', 'E_físico', 'Sentimiento_ánimo', 'Sentimiento_físico',
        'G_B_A', 'v2_num'
    ]
    
    X = df.drop(columns=[col for col in columnas_a_eliminar if col in df.columns], errors='ignore')
    
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.dropna(axis=1, how='all')
    X = X.fillna(X.mean()).fillna(0)
    
    # 6.Split 70/30
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=random_state, stratify=stratificar
    )
    
    # 7.Escalado selectivo
    scaler = StandardScaler()
    columnas_a_escalar = [
        'TempEXTHIC', 'TempEXTMED', 'TempEXTHFC', 'HumEXTHIC', 
        'HumEXTMED', 'HumEXTHFC', 'TempINTMIN', 'TempINTMAX', 
        'TempINTMED', 'TempINTQ1', 'TempINTQ2', 'TempINTQ3',
        'LumINTMIN', 'LumINTMAX', 'LumINTMED', 'LumINTQ1',
        'LumINTQ2', 'LumINTQ3', 'HumINTMIN', 'HumINTMAX', 
        'HumINTMED', 'HumINTQ1', 'HumINTQ2', 'HumINTQ3',
        'Luminosidad', 'Ruido', 'Temperatura', 'Ambiente_cargado', 'Comodidad_aula'
    ]
    
    cols_escalar_presentes = [c for c in columnas_a_escalar if c in X_train.columns]
    
    if cols_escalar_presentes:
        X_train[cols_escalar_presentes] = scaler.fit_transform(X_train[cols_escalar_presentes])
        X_test[cols_escalar_presentes] = scaler.transform(X_test[cols_escalar_presentes])
    

    return X_train, X_test, y_train, y_test