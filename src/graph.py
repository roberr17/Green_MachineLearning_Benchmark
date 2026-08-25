import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from math import pi
import warnings

warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({
    'font.weight': 'bold', 
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'figure.titleweight': 'bold'
})

colores_modelos = {
    'SVM': '#27ae60',                 # Verde
    'KNN': '#2980b9',                 # Azul
    'LogisticRegression': '#f39c12',  # Naranja
    'RandomForest': '#c0392b',        # Rojo
    'GradientBoosting': '#8e44ad'     # Morado
}

colores_hpo = {
    'GridSearch': '#34495e',    # Gris azulado oscuro 
    'RandomSearch': '#2980b9',  # Azul medio 
    'HalvingSearch': '#7f8c8d'  # Gris claro 
}

ID_EJECUCION = "test"
BASE_DIR = Path(__file__).resolve().parent.parent
BASE_GRAPH_DIR = BASE_DIR / 'results' / f'figures-{ID_EJECUCION}'
CSV_PATH = BASE_GRAPH_DIR / f'registro_ejecucion_automatica_{ID_EJECUCION}.csv'

def load_data():
    if not CSV_PATH.exists():
        print(f"❌ Error: No se encuentra el archivo en {CSV_PATH}")
        return None
    return pd.read_csv(CSV_PATH)

def plot_4_1_macro(df):
    out_dir = BASE_GRAPH_DIR / '4.1_Vision_Macro'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Consumo y Tiempo Global
    df_mean = df.groupby('Modelo')[['Consumo_Total_mWh', 'Tiempo_Segundos']].mean().reset_index()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    sns.barplot(data=df_mean, x='Modelo', y='Consumo_Total_mWh', ax=ax1, palette='YlOrRd', edgecolor='black')
    ax1.set_title('Consumo Medio Global por Modelo (mWh)', pad=15)
    ax1.set_ylim(0, df_mean['Consumo_Total_mWh'].max() * 1.2)
    for p in ax1.patches: ax1.annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='bottom', fontweight='bold', xytext=(0,5), textcoords='offset points')
    
    sns.barplot(data=df_mean, x='Modelo', y='Tiempo_Segundos', ax=ax2, palette='Blues', edgecolor='black')
    ax2.set_title('Tiempo Medio Global por Modelo (s)', pad=15)
    ax2.set_ylim(0, df_mean['Tiempo_Segundos'].max() * 1.2)
    for p in ax2.patches: ax2.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='bottom', fontweight='bold', xytext=(0,5), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(out_dir / '1_Consumo_Tiempo_Global.png', dpi=300); plt.close()

    # 2. Hardware Stack Global
    df_hw = df.groupby('Modelo')[['CPU_mWh', 'RAM_mWh', 'GPU_mWh', 'Consumo_Total_mWh']].mean().reset_index()
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.bar(df_hw['Modelo'], df_hw['CPU_mWh'], label='CPU', color='#ff99cc', edgecolor='black')
    ax.bar(df_hw['Modelo'], df_hw['RAM_mWh'], bottom=df_hw['CPU_mWh'], label='RAM', color='#66b3ff', edgecolor='black')
    ax.bar(df_hw['Modelo'], df_hw['GPU_mWh'], bottom=df_hw['CPU_mWh']+df_hw['RAM_mWh'], label='GPU', color='#99ff99', edgecolor='black')
    max_consumo = df_hw['Consumo_Total_mWh'].max()
    ax.set_ylim(0, max_consumo * 1.35)
    for i, row in df_hw.iterrows():
        txt = f"CPU: {row['CPU_mWh']:.1f}\nRAM: {row['RAM_mWh']:.1f}\nGPU: {row['GPU_mWh']:.1f}\nTOTAL: {row['Consumo_Total_mWh']:.1f}"
        ax.text(i, row['Consumo_Total_mWh'] + (max_consumo * 0.03), txt, ha='center', va='bottom', fontsize=9, fontweight='bold', bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor="black", alpha=0.9))
    plt.title('Desglose de la Huella Energética por Hardware', pad=20)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / '2_Hardware_Stack_Global.png', dpi=300); plt.close()

    # 3. Donuts de Huella
    df_co2_mod = df.groupby('Modelo')['Emisiones_CO2_g'].sum().reset_index().sort_values('Emisiones_CO2_g', ascending=False)
    plt.figure(figsize=(9, 7)) 
    wedges, texts, autotexts = plt.pie(
        df_co2_mod['Emisiones_CO2_g'], 
        labels=None, 
        colors=sns.color_palette("Set2"), 
        autopct='%1.1f%%', 
        startangle=140, 
        pctdistance=0.75, 
        wedgeprops=dict(width=0.4, edgecolor='w', linewidth=2), 
        textprops={'fontweight': 'bold', 'fontsize': 10}
    )
    plt.text(0, 0, f"CO2 Total\n{df_co2_mod['Emisiones_CO2_g'].sum():.4f} g", ha='center', va='center', fontsize=12, fontweight='bold')
    plt.title('Huella de Carbono Distribuida por Algoritmo', pad=20)
    plt.legend(wedges, df_co2_mod['Modelo'], title="Algoritmos", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
    plt.tight_layout()
    plt.savefig(out_dir / '3_Donut_CO2_Modelos.png', dpi=300, bbox_inches='tight'); plt.close()

def plot_model_analysis(df, model_name, folder_prefix):
    out_dir = BASE_GRAPH_DIR / f'{folder_prefix}_{model_name}'
    out_dir.mkdir(parents=True, exist_ok=True)
    df_m = df[df['Modelo'] == model_name].copy()
    
    df_clas = df_m[df_m['Metrica_Nombre'] == 'Accuracy']
    df_reg = df_m[df_m['Metrica_Nombre'] == 'MSE']

    df_hw = df_m[['CPU_mWh', 'RAM_mWh', 'GPU_mWh', 'Consumo_Total_mWh']].mean()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar([model_name], df_hw['CPU_mWh'], label='CPU', color='#ff99cc', edgecolor='black', width=0.5)
    ax.bar([model_name], df_hw['RAM_mWh'], bottom=df_hw['CPU_mWh'], label='RAM', color='#66b3ff', edgecolor='black', width=0.5)
    ax.bar([model_name], df_hw['GPU_mWh'], bottom=df_hw['CPU_mWh']+df_hw['RAM_mWh'], label='GPU', color='#99ff99', edgecolor='black', width=0.5)
    ax.set_ylim(0, df_hw['Consumo_Total_mWh'] * 1.25)
    plt.text(0, df_hw['Consumo_Total_mWh'] + (df_hw['Consumo_Total_mWh']*0.05), f"Total: {df_hw['Consumo_Total_mWh']:.2f} mWh", ha='center', fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"))
    plt.title(f'Desglose Hardware Promedio: {model_name}')
    plt.ylabel('mWh')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / '1_RendimientoBase_Hardware.png', dpi=300); plt.close()

    # Radar Chart
    stats = df_m.agg({'CPU_mWh': 'mean', 'RAM_mWh': 'mean', 'GPU_mWh': 'mean', 'Tiempo_Segundos': 'mean'})
    stats_acc = df_clas['Metrica_Valor'].mean() if not df_clas.empty else 0
    stats_mse = df_reg['Metrica_Valor'].mean() if not df_reg.empty else 0

    global_stats = df.groupby('Modelo').agg({'CPU_mWh': 'mean', 'RAM_mWh': 'mean', 'GPU_mWh': 'mean', 'Tiempo_Segundos': 'mean'})
    df_acc_g = df[df['Metrica_Nombre'] == 'Accuracy']
    df_mse_g = df[df['Metrica_Nombre'] == 'MSE']
    
    mean_stats = df.agg({'CPU_mWh': 'mean', 'RAM_mWh': 'mean', 'GPU_mWh': 'mean', 'Tiempo_Segundos': 'mean'})
    mean_acc = df_acc_g['Metrica_Valor'].mean() if not df_acc_g.empty else 0
    mean_mse = df_mse_g['Metrica_Valor'].mean() if not df_mse_g.empty else 0

    def norm_low(val, min_v, max_v): return 1 - ((val - min_v) / (max_v - min_v + 1e-9))
    def norm_high(val, min_v, max_v): return (val - min_v) / (max_v - min_v + 1e-9)

    val_cpu = norm_low(stats['CPU_mWh'], global_stats['CPU_mWh'].min(), global_stats['CPU_mWh'].max())
    val_ram = norm_low(stats['RAM_mWh'], global_stats['RAM_mWh'].min(), global_stats['RAM_mWh'].max())
    val_gpu = norm_low(stats['GPU_mWh'], global_stats['GPU_mWh'].min(), global_stats['GPU_mWh'].max())
    val_time = norm_low(stats['Tiempo_Segundos'], global_stats['Tiempo_Segundos'].min(), global_stats['Tiempo_Segundos'].max())
    val_acc = norm_high(stats_acc, df_acc_g['Metrica_Valor'].min(), df_acc_g['Metrica_Valor'].max()) if stats_acc > 0 else 0
    val_mse = norm_low(stats_mse, df_mse_g['Metrica_Valor'].min(), df_mse_g['Metrica_Valor'].max()) if stats_mse > 0 else 0
    
    m_cpu = norm_low(mean_stats['CPU_mWh'], global_stats['CPU_mWh'].min(), global_stats['CPU_mWh'].max())
    m_ram = norm_low(mean_stats['RAM_mWh'], global_stats['RAM_mWh'].min(), global_stats['RAM_mWh'].max())
    m_gpu = norm_low(mean_stats['GPU_mWh'], global_stats['GPU_mWh'].min(), global_stats['GPU_mWh'].max())
    m_time = norm_low(mean_stats['Tiempo_Segundos'], global_stats['Tiempo_Segundos'].min(), global_stats['Tiempo_Segundos'].max())
    m_acc = norm_high(mean_acc, df_acc_g['Metrica_Valor'].min(), df_acc_g['Metrica_Valor'].max()) if mean_acc > 0 else 0
    m_mse = norm_low(mean_mse, df_mse_g['Metrica_Valor'].min(), df_mse_g['Metrica_Valor'].max()) if mean_mse > 0 else 0

    values = [val_cpu, val_ram, val_gpu, val_time, val_acc, val_mse]
    mean_values = [m_cpu, m_ram, m_gpu, m_time, m_acc, m_mse]
    real_values = [stats['CPU_mWh'], stats['RAM_mWh'], stats['GPU_mWh'], stats['Tiempo_Segundos'], stats_acc, stats_mse]
    
    categorias = ['CPU\n(Eficiencia)', 'RAM\n(Eficiencia)', 'GPU\n(Eficiencia)', 'Velocidad', 'Accuracy\n(Clasificación)', 'MSE\n(Regresión)']
    N = len(categorias)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    
    values += values[:1]
    mean_values += mean_values[:1]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_theta_offset(pi / 2); ax.set_theta_direction(-1)
    
    locs, labels = plt.xticks(angles[:-1], categorias, color='grey', size=9, fontweight='bold')
    for label in labels:
        label.set_zorder(10)
        label.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.9, pad=0.1))

    ax.set_rlabel_position(0); plt.yticks([0.25, 0.5, 0.75], ["Pobre", "Medio", "Excelente"], color="grey", size=8); plt.ylim(0, 1.25)
    
    ax.plot(angles, mean_values, linewidth=1.5, linestyle='--', color='gray', label='Media Global')
    ax.fill(angles, mean_values, color='gray', alpha=0.15)

    ax.plot(angles, values, linewidth=3, linestyle='solid', color='#e74c3c', label=model_name)
    ax.fill(angles, values, '#e74c3c', alpha=0.25)
    
    for idx, angulo in enumerate(angles[:-1]):
        val_real = real_values[idx]
        if val_real == 0: txt = "N/A"
        elif idx < 3: txt = f"{val_real:.1f} mWh"
        elif idx == 3: txt = f"{val_real:.2f} s"
        else: txt = f"{val_real:.3f}"
        
        ax.text(angulo, values[idx] + 0.15, txt, ha='center', va='center', fontsize=9, fontweight='bold', color='#111111', bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor='#e74c3c', alpha=0.9), zorder=10)

    plt.title(f'Radar Integral: {model_name} vs Media Global\n(Puntos exteriores = Mejor)', pad=30, y=1.05)
    plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / '1_RendimientoBase_Radar.png', dpi=300); plt.close()

    hpo_order = sorted(df['Tecnica_HPO'].unique().tolist())
    hpo_palette = {hpo: colores_hpo.get(hpo, '#bdc3c7') for hpo in hpo_order}
    
    def annotate_bars(ax, is_consumo=False):
        max_y = ax.get_ylim()[1] 
        for p in ax.patches:
            height = p.get_height()
            if not np.isnan(height) and height > 0:
                texto = f"{height:.1f}" if is_consumo else f"{height:.3f}"
                ax.annotate(texto, 
                            (p.get_x() + p.get_width() / 2., height + (max_y * 0.02)),
                            ha='center', va='bottom', fontsize=10, fontweight='bold', 
                            color='black', rotation=90)

    fig_cons, ax_cons = plt.subplots(figsize=(7, 6))
    df_cons_9 = df_m.groupby(['Variante_Target', 'Tecnica_HPO'])['Consumo_Total_mWh'].mean().reset_index()
    sns.barplot(data=df_cons_9, x='Variante_Target', y='Consumo_Total_mWh', hue='Tecnica_HPO', hue_order=hpo_order, ax=ax_cons, edgecolor='black', palette=hpo_palette)
    
    ax_cons.set_ylabel('Consumo Total (mWh)', fontweight='bold')
    ax_cons.set_xlabel('')
    ax_cons.set_ylim(0, df_cons_9['Consumo_Total_mWh'].max() * 1.35)
    ax_cons.tick_params(axis='x', rotation=0)
    annotate_bars(ax_cons, is_consumo=True)
    
    ax_cons.set_title(f'Sensibilidad del Consumo - {model_name}', pad=40, fontweight='bold', fontsize=13)
    if ax_cons.get_legend():
        handles, labels = ax_cons.get_legend_handles_labels()
        ax_cons.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=len(hpo_order), fontsize=10)
        
    plt.tight_layout()
    plt.savefig(out_dir / '2a_Impacto_Consumo.png', dpi=400, bbox_inches='tight')
    plt.close()


    if not df_clas.empty:
        fig_acc, ax_acc = plt.subplots(figsize=(7, 6))
        df_acc_9 = df_clas.groupby(['Variante_Target', 'Tecnica_HPO'])['Metrica_Valor'].mean().reset_index()
        sns.barplot(data=df_acc_9, x='Variante_Target', y='Metrica_Valor', hue='Tecnica_HPO', hue_order=hpo_order, ax=ax_acc, edgecolor='black', palette=hpo_palette)
        
        ax_acc.set_ylabel('Accuracy', fontweight='bold')
        ax_acc.set_xlabel('')
        ax_acc.set_ylim(0, df_acc_9['Metrica_Valor'].max() * 1.35)
        ax_acc.tick_params(axis='x', rotation=0)
        annotate_bars(ax_acc, is_consumo=False)
        
        ax_acc.set_title(f'Sensibilidad del Accuracy - {model_name}', pad=40, fontweight='bold', fontsize=13)
        if ax_acc.get_legend():
            handles, labels = ax_acc.get_legend_handles_labels()
            ax_acc.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=len(hpo_order), fontsize=10)
            
        plt.tight_layout()
        plt.savefig(out_dir / '2b_Impacto_Accuracy.png', dpi=400, bbox_inches='tight')
        plt.close()

    if not df_reg.empty:
        fig_mse, ax_mse = plt.subplots(figsize=(7, 6))
        df_mse_9 = df_reg.groupby(['Variante_Target', 'Tecnica_HPO'])['Metrica_Valor'].mean().reset_index()
        sns.barplot(data=df_mse_9, x='Variante_Target', y='Metrica_Valor', hue='Tecnica_HPO', hue_order=hpo_order, ax=ax_mse, edgecolor='black', palette=hpo_palette)
        
        ax_mse.set_ylabel('MSE', fontweight='bold')
        ax_mse.set_xlabel('')
        ax_mse.set_ylim(0, df_mse_9['Metrica_Valor'].max() * 1.35)
        ax_mse.tick_params(axis='x', rotation=0)
        annotate_bars(ax_mse, is_consumo=False)
        
        ax_mse.set_title(f'Sensibilidad del MSE - {model_name}', pad=40, fontweight='bold', fontsize=13)
        if ax_mse.get_legend():
            handles, labels = ax_mse.get_legend_handles_labels()
            ax_mse.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=len(hpo_order), fontsize=10)
            
        plt.tight_layout()
        plt.savefig(out_dir / '2c_Impacto_MSE.png', dpi=400, bbox_inches='tight')
        plt.close()

def plot_4_7_tradeoff(df):
    out_dir = BASE_GRAPH_DIR / '4.7_TradeOff_Global'
    out_dir.mkdir(parents=True, exist_ok=True)

    df_acc = df[df['Metrica_Nombre'] == 'Accuracy']
    df_mse = df[df['Metrica_Nombre'] == 'MSE']
    targets = df['Variante_Target'].unique()

    # 1. PARETOS ESPECÍFICOS POR TARGET
    for target in targets:
        df_t = df[df['Variante_Target'] == target]
        if df_t.empty: continue
        
        metrica = df_t['Metrica_Nombre'].iloc[0]
        df_pareto_t = df_t.groupby(['Modelo', 'Tecnica_HPO'])[['Consumo_Total_mWh', 'Metrica_Valor']].mean().reset_index()
        
        plt.figure(figsize=(10, 6))
        palette_choice = 'husl' if metrica == 'MSE' else 'deep'
        sns.scatterplot(data=df_pareto_t, x='Consumo_Total_mWh', y='Metrica_Valor', hue='Modelo', style='Tecnica_HPO', s=250, alpha=0.85, edgecolor='black', palette=palette_choice)
        
        titulo = f'Frontera de Pareto Específica: {target}\n({metrica} - {"Inferior" if metrica == "MSE" else "Superior"} es mejor)'
        plt.title(titulo, pad=20)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Modelo / HPO")
        plt.tight_layout()
        plt.savefig(out_dir / f'1_Pareto_Target_{target}.png', dpi=300); plt.close()

    # 2. MATRICES DE DECISIÓN 
    for target in targets:
        df_t = df[df['Variante_Target'] == target]
        if df_t.empty: continue
        
        metrica = df_t['Metrica_Nombre'].iloc[0]
        
        pivot_met = df_t.pivot_table(index='Modelo', columns='Tecnica_HPO', values='Metrica_Valor', aggfunc='mean')
        pivot_cons = df_t.pivot_table(index='Modelo', columns='Tecnica_HPO', values='Consumo_Total_mWh', aggfunc='mean')
        
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        
        cmap_met = 'viridis' if metrica == 'Accuracy' else 'viridis_r'
        sns.heatmap(pivot_met, annot=True, fmt=".3f", cmap=cmap_met, ax=ax1, linewidths=.5, cbar_kws={'label': metrica})
        
        ax1.set_title(f'Matriz de Rendimiento: {metrica} - {target}', fontweight='bold', pad=15)
        ax1.set_xlabel('Técnica HPO', fontweight='bold')
        ax1.set_ylabel('Algoritmo', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(out_dir / f'2_Matriz_Rendimiento_{target}.png', dpi=300, bbox_inches='tight')
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(pivot_cons, annot=True, fmt=".1f", cmap='YlOrRd', ax=ax2, linewidths=.5, cbar_kws={'label': 'mWh'})
        
        ax2.set_title(f'Matriz de Huella Energética (mWh) - {target}', fontweight='bold', pad=15)
        ax2.set_xlabel('Técnica HPO', fontweight='bold')
        ax2.set_ylabel('Algoritmo', fontweight='bold') # Volvemos a poner el ylabel
        
        plt.tight_layout()
        plt.savefig(out_dir / f'2_Matriz_Consumo_{target}.png', dpi=300, bbox_inches='tight')
        plt.close(fig2)

    for target in targets:
        df_t = df[df['Variante_Target'] == target].copy()
        if df_t.empty: continue
        
        df_mean = df_t.groupby('Modelo').agg({
            'Consumo_Total_mWh': 'mean', 
            'Metrica_Valor': 'mean', 
            'Metrica_Nombre': 'first'
        }).reset_index().sort_values('Consumo_Total_mWh')

        df_mean = df_mean.reset_index(drop=True)

        metrica = df_mean['Metrica_Nombre'].iloc[0]
        fig, ax1 = plt.subplots(figsize=(10, 6))

        ax1.set_xlabel('Algoritmo', fontweight='bold')
        ax1.set_ylabel('Consumo Medio (mWh)', color='#333333', fontweight='bold')
        
        # Pintar las barras
        colores_barras = [colores_modelos.get(m, '#aaaaaa') for m in df_mean['Modelo']]
        bars = ax1.bar(df_mean['Modelo'], df_mean['Consumo_Total_mWh'], color=colores_barras, alpha=0.8, edgecolor='black', linewidth=1.2)
        ax1.tick_params(axis='y', labelcolor='black')
        
        ax1_max = df_mean['Consumo_Total_mWh'].max() * 1.35
        ax1.set_ylim(0, ax1_max)
        ax1.grid(False) 

        ax2 = ax1.twinx()  
        color_line = '#2c3e50'
        ax2.set_ylabel(f'Rendimiento ({metrica})', color=color_line, fontweight='bold')
        
        ax2.plot(df_mean['Modelo'], df_mean['Metrica_Valor'], color=color_line, marker='o', linestyle='-', linewidth=3, markersize=10, markerfacecolor='white', markeredgewidth=2)
        ax2.tick_params(axis='y', labelcolor=color_line)
        
        min_val, max_val = df_mean['Metrica_Valor'].min(), df_mean['Metrica_Valor'].max()
        rango = (max_val - min_val) if (max_val - min_val) > 0 else max_val * 0.1
        ax2_min = min_val - (rango * 0.6)
        ax2_max = max_val + (rango * 0.8)
        ax2.set_ylim(ax2_min, ax2_max)

        for idx, row in df_mean.iterrows():
            bar_val = row['Consumo_Total_mWh']
            line_val = row['Metrica_Valor']

            if bar_val < (ax1_max * 0.15):
                ax1.text(idx, bar_val + (ax1_max * 0.02), f"{bar_val:.0f} mWh", 
                         ha='center', va='bottom', fontsize=10, fontweight='bold', color='black',
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor='none', alpha=0.7))
            
            else:
                posicion_y = ax1_max * 0.1  
                
                ax1.text(idx, posicion_y, f"{bar_val:.0f} mWh", 
                         ha='center', va='center', fontsize=10, fontweight='bold', color='black',
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor='none', alpha=0.9))

            ax2.annotate(f"{line_val:.3f}", 
                         (idx, line_val), 
                         ha='center', va='bottom', 
                         fontsize=10, fontweight='bold', color='black', 
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor='black', alpha=0.9), 
                         xytext=(0, 15), textcoords='offset points', zorder=10)

        ax2.grid(True, linestyle='--', alpha=0.5)

        plt.title(f'Dualidad Global: Consumo vs. Rendimiento - {target}', fontsize=16, pad=20)
        fig.tight_layout()
        plt.savefig(out_dir / f'3_Dual_Axis_Global_{target}.png', dpi=300, bbox_inches='tight')
        plt.close()

# =====================================================================
def main():
    print(f"\n{'='*70}")
    print("GRÁFICAS")
    print(f"{'='*70}")
    
    df = load_data()
    if df is None: return
    
    print("📊 Generando 4.1. Visión Macro...")
    plot_4_1_macro(df)
    
    map_modelos = {'LogisticRegression': '4.2', 'KNN': '4.3', 'RandomForest': '4.4', 'SVM': '4.5', 'GradientBoosting': '4.6'}
    
    for mod in df['Modelo'].unique():
        prefix = map_modelos.get(mod, '4.X')
        print(f"🔬 Procesando {prefix} Análisis Individual: {mod}...")
        plot_model_analysis(df, mod, prefix)
            
    print("4.7 - Tradeoff")
    plot_4_7_tradeoff(df)
    
    print(f"\n🎉 Trabajo finalizado en {BASE_GRAPH_DIR}")
    print("="*70)

if __name__ == "__main__":
    main()