import os
import time
import warnings
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from codecarbon import EmissionsTracker
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.exceptions import ConvergenceWarning

# Silenciamos las advertencias molestas
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from data_processing import load_and_preprocess_completo
from models import get_model
from hpo_manager import get_hpo_optimizer

BASE_DIR = Path(__file__).resolve().parent.parent
FILEPATH = BASE_DIR / 'data' / 'raw' / 'Final_Data_nov-mar.csv'
OUTPUT_DIR = BASE_DIR / 'results' / 'emissions_tfg2'
CSV = BASE_DIR / 'results' / 'figures-TFG' / 'registro_ejecucion_automatica_TFG.csv'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def experimento_ya_ejecutado(tipo_target, modelo_nombre, tecnica_nombre, seed):
    if not CSV.exists():
        return False
    df = pd.read_csv(CSV)
    existe = df[
        (df['Variante_Target'] == tipo_target) &
        (df['Modelo'] == modelo_nombre) &
        (df['Tecnica_HPO'] == tecnica_nombre) &
        (df['Semilla'] == seed)
    ]
    return not existe.empty

def realizar_calentamiento(tipo_target, modelo_nombre, tecnica_dummy):
    print(f"\n[WARM-UP]:  {modelo_nombre}...")
    X_d, X_dt, y_d, y_dt = load_and_preprocess_completo(FILEPATH, 42, tipo_target)
    modelo_base = get_model(modelo_nombre, 42, tipo_target)
    optimizador = get_hpo_optimizer(modelo_base, modelo_nombre, tecnica_dummy, tipo_target)
    
    tracker_dummy = EmissionsTracker(measure_power_secs=10, save_to_file=False, log_level="error")
    tracker_dummy.start()
    optimizador.fit(X_d, y_d)
    tracker_dummy.stop()
    
    for _ in tqdm(range(30), desc="Estabilizando sensores tras WARM-UP", unit="s", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}s"):
        time.sleep(1)
    print("Calentamiento completado.\n")

def run_single_seed_experiment(tipo_target, modelo_nombre, tecnica_nombre, seed, experimento_actual, total_experimentos):
    run_name = f"T2_{tipo_target[:5]}_{modelo_nombre[:4]}_{tecnica_nombre[:4]}_S{seed}"
    
    print(f"\n{'='*80}")
    print(f"EXPERIMENTO [{experimento_actual}/{total_experimentos}]: {tipo_target} | {modelo_nombre} | {tecnica_nombre} | S{seed}")
    print(f"{'='*80}")
    
    # 2. Ejecución Real
    print(f"\nOptimizando hiperparámetros...")
    X_train, X_test, y_train, y_test = load_and_preprocess_completo(FILEPATH, seed, tipo_target)
    modelo_base = get_model(modelo_nombre, seed, tipo_target)
    optimizador = get_hpo_optimizer(modelo_base, modelo_nombre, tecnica_nombre, tipo_target)
    
    tracker = EmissionsTracker(project_name=run_name, output_dir=str(OUTPUT_DIR), measure_power_secs=1, log_level="error")
    
    t_inicio = time.time()
    tracker.start()
    
    optimizador.fit(X_train, y_train)
    y_pred = optimizador.predict(X_test)
    
    tracker.stop()
    tiempo_segundos = time.time() - t_inicio
    
    time.sleep(2) # Margen de seguridad para escritura de CodeCarbon
    
    # 3. Extracción de Métricas
    if "regresion" in tipo_target:
        metrica_val = mean_squared_error(y_test, y_pred)
        metrica_nombre = "MSE"
    else:
        metrica_val = accuracy_score(y_test, y_pred)
        metrica_nombre = "Accuracy"
        
    em_df = pd.read_csv(OUTPUT_DIR / "emissions.csv")
    last_run = em_df.iloc[-1]
    
    cpu_mwh = last_run['cpu_energy'] * 1_000_000
    ram_mwh = last_run['ram_energy'] * 1_000_000
    gpu_mwh = last_run['gpu_energy'] * 1_000_000
    total_mwh = last_run['energy_consumed'] * 1_000_000
    emisiones_g = last_run['emissions'] * 1000
    
    print(f"\n RESULTADOS:")
    print(f"-TIEMPO       : {tiempo_segundos:.2f} s")
    print(f"-{metrica_nombre:<12} : {metrica_val:.4f}")
    print(f"-CONSUMO TOTAL: {total_mwh:.4f} mWh")
    print(f"-EMISIONES CO2: {emisiones_g:.5f} g")
    print(f"-MEJORES PARAMS: {optimizador.best_params_}")
    
    # 4. Guardado de Datos
    resultado_dict = {
        "Variante_Target": tipo_target,
        "Modelo": modelo_nombre,
        "Tecnica_HPO": tecnica_nombre,
        "Semilla": int(seed),
        "Mejores_Params": str(optimizador.best_params_),
        "Tiempo_Segundos": tiempo_segundos,
        "Metrica_Nombre": metrica_nombre,
        "Metrica_Valor": metrica_val,
        "CPU_mWh": cpu_mwh,
        "RAM_mWh": ram_mwh,
        "GPU_mWh": gpu_mwh,
        "Consumo_Total_mWh": total_mwh,
        "Emisiones_CO2_g": emisiones_g
    }
    
    df_nuevo = pd.DataFrame([resultado_dict])
    
    if CSV.exists():
        df_historico = pd.read_csv(CSV)
        df_historico = df_historico[~(
            (df_historico['Variante_Target'] == tipo_target) &
            (df_historico['Modelo'] == modelo_nombre) &
            (df_historico['Tecnica_HPO'] == tecnica_nombre) &
            (df_historico['Semilla'] == int(seed))
        )]
        df_final = pd.concat([df_historico, df_nuevo], ignore_index=True)
    else:
        df_final = df_nuevo
        
    df_final.to_csv(CSV, index=False)
    
    # 5. Pausa de estabilización entre experimentos 
    print("")
    for _ in tqdm(range(30), desc="Estabilizando CodeCarbon", unit="s", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}s"):
        time.sleep(1)


def main():
    os.system('cls' if os.name == 'nt' else 'clear')
    print("="*80)
    print("INICIANDO EJECUCIÓN AUTOMÁTICA")
    print("="*80)
    

    targets_animicos = [
        "3_clases",
        "5_clases",
        "regresion"
    ]
    
    modelos = ["LogisticRegression", "KNN" , "RandomForest" ,"SVM" , "GradientBoosting" ]
    tecnicas_hpo = ["GridSearch", "RandomSearch", "HalvingSearch"]

    semillas = [16, 406, 883]
    
    print(f"Semillas fijadas para esta ejecución: {semillas}")
    print("="*80)
    
    total_experimentos = len(targets_animicos) * len(modelos) * len(tecnicas_hpo) * len(semillas)
    experimento_actual = 1
    
    for target in targets_animicos: 
        for modelo in modelos:
            experimentos_pendientes = False
            for hpo in tecnicas_hpo:
                for seed in semillas:
                    if not experimento_ya_ejecutado(target, modelo, hpo, seed):
                        experimentos_pendientes = True
                        break
                if experimentos_pendientes: break
            
            if experimentos_pendientes:
                try:
                    realizar_calentamiento(target, modelo, tecnicas_hpo[0])
                except Exception as e:
                    print(f"Aviso en el calentamiento de {modelo}: {e}")

            # --- BUCLE DE EJECUCIÓN ---
            for hpo in tecnicas_hpo:
                for seed in semillas:
                    
                    if experimento_ya_ejecutado(target, modelo, hpo, seed):
                        print(f"Saltando experimento ya procesado: [{experimento_actual}/{total_experimentos}] {target} | {modelo} | {hpo} | S{seed}")
                        experimento_actual += 1
                        continue
                        
                    try:
                        run_single_seed_experiment(target, modelo, hpo, seed, experimento_actual, total_experimentos)
                    except Exception as e:
                        print(f"\nERROR CRÍTICO en {modelo} - {hpo} - S{seed}: {e}")
                        print("Saltando al siguiente experimento para no detener la cola...")
                    
                    experimento_actual += 1

    print("\n" + "="*80)
    print("EJECUCIÓN COMPLETADA CON ÉXITO!")
    print(f" Ubicacion del CSV con los resultados: {CSV}")
    print("="*80)

if __name__ == "__main__":
    main()