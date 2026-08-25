import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.weight': 'bold', 
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'figure.titleweight': 'bold'
})

ID_EJECUCION = "test"
BASE_DIR = Path(__file__).resolve().parent.parent
BASE_GRAPH_DIR = BASE_DIR / 'results' / f'figures-{ID_EJECUCION}'
CSV_PATH = BASE_GRAPH_DIR / f'registro_ejecucion_automatica_{ID_EJECUCION}.csv'

def load_data():
    if not CSV_PATH.exists():
        print(f"❌ Error: No se encuentra el archivo en {CSV_PATH}")
        return None
    return pd.read_csv(CSV_PATH)

def calcular_score_roi(df_target, peso_rendimiento=0.5, peso_consumo=0.5):
    df_mean = df_target.groupby(['Modelo', 'Tecnica_HPO']).agg({
        'Consumo_Total_mWh': 'mean',
        'Metrica_Valor': 'mean',
        'Metrica_Nombre': 'first'
    }).reset_index()

    metrica = df_mean['Metrica_Nombre'].iloc[0]
    
    # 1. Normalizar Consumo 
    min_cons = df_mean['Consumo_Total_mWh'].min()
    max_cons = df_mean['Consumo_Total_mWh'].max()
    rango_cons = max_cons - min_cons if max_cons != min_cons else 1
    df_mean['Norm_Eficiencia'] = (max_cons - df_mean['Consumo_Total_mWh']) / rango_cons

    # 2. Normalizar Rendimiento Predictivo
    min_met = df_mean['Metrica_Valor'].min()
    max_met = df_mean['Metrica_Valor'].max()
    rango_met = max_met - min_met if max_met != min_met else 1
    
    if metrica == 'Accuracy':
        df_mean['Norm_Rendimiento'] = (df_mean['Metrica_Valor'] - min_met) / rango_met
    else: # MSE
        df_mean['Norm_Rendimiento'] = (max_met - df_mean['Metrica_Valor']) / rango_met

    df_mean['Score_ROI'] = ((df_mean['Norm_Rendimiento'] * peso_rendimiento) + 
                            (df_mean['Norm_Eficiencia'] * peso_consumo)) * 100
                            
    return df_mean, metrica

def plot_matrices_roi(df):
    out_dir = BASE_GRAPH_DIR / '4.7_TradeOff_Global' / 'ROI_Matrices'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    targets = df['Variante_Target'].unique()
    
    for target in targets:
        df_t = df[df['Variante_Target'] == target].copy()
        if df_t.empty: continue
        
        # Calcular los scores
        df_scored, metrica = calcular_score_roi(df_t)
        
        # Crear matriz pivote
        pivot_roi = df_scored.pivot_table(index='Modelo', columns='Tecnica_HPO', values='Score_ROI')
        
        # Graficar Heatmap
        plt.figure(figsize=(10, 7))
        
        sns.heatmap(pivot_roi, annot=True, fmt=".1f", cmap="RdYlGn", 
                    linewidths=1, linecolor='black', vmin=0, vmax=100,
                    cbar_kws={'label': 'Score de Calidad (0-100)'})
        
        plt.title(f'Índice de Calidad: ROI Energético-Predictivo\nTarget: {target}', fontsize=16, pad=20)
        plt.xlabel('Técnica de Optimización (HPO)', fontsize=12, fontweight='bold')
        plt.ylabel('Arquitectura del Modelo', fontsize=12, fontweight='bold')
        
        # Añadir pequeña nota explicativa en el gráfico (Actualizada a 50/50)
        nota = f"Cálculo: 50% Rendimiento ({metrica}) + 50% Eficiencia (mWh)\n100 = Combinación Perfecta | 0 = Peor Combinación"
        plt.figtext(0.5, -0.05, nota, wrap=True, horizontalalignment='center', fontsize=10, style='italic', bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
        
        plt.tight_layout()
        plt.savefig(out_dir / f'Matriz_ROI_{target}.png', dpi=300, bbox_inches='tight')
        plt.close()

def main():
    print(f"\n{'='*70}")
    print("ROI ENERGÉTICO (50/50)")
    print(f"{'='*70}")
    
    df = load_data()
    if df is None: return
    
    plot_matrices_roi(df)
    
    print(f"Matrices generadas ")
    print("="*70)

if __name__ == "__main__":
    main()