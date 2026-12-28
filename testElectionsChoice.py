#%% 1. Import e Caricamento Dati
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import xgboost as xgb
import shap
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import os
import re
import seaborn as sns

# Caricamento e deframmentazione del DataFrame
df = pd.read_csv("itanes_dataset.csv").copy()

# Mappatura completa partiti dal questionario ITANES (Q10LHb)
nomi_partiti_completi = {
    1: "Fratelli d'Italia",
    2: "Lega",
    3: "Forza Italia",
    4: "Azione - Italia Viva",
    5: "Movimento 5 Stelle",
    6: "Partito Democratico",
    7: "+Europa",
    8: "Italexit",
    9: "Alleanza Verdi e Sinistra",
    10: "Impegno Civico",
    11: "Noi Moderati",
    12: "Altro partito"
}

destra_codes = [1, 2, 3, 11]

# Pulizia risposte non valide (94=Non applica, 98=Non so, 99=No risposta)
cols_da_pulire = ['D01', 'eta_classe', 'scol', 'D09', 'Q10LHb']
for col in cols_da_pulire:
    if col in df.columns:
        df[col] = df[col].replace([94, 98, 99], np.nan)

# -------------------------------------------------------------------------
# 2. Regressione Logistica Multinomiale
# -------------------------------------------------------------------------
df_destra = df[df['Q10LHb'].isin(destra_codes)].copy()

# Filtriamo solo Uomini (1) e Donne (2) per stabilità numerica
data_reg = df_destra[df_destra['D01'].isin([1, 2])].dropna(
    subset=['Q10LHb', 'D01', 'eta_classe', 'scol']
).copy()

# Label Encoding numerico per statsmodels (0 = Fratelli d'Italia)
le_reg = LabelEncoder()
data_reg['target_num'] = le_reg.fit_transform(data_reg['Q10LHb'])

# Nomi reali corrispondenti ai codici trasformati
nomi_classi = [nomi_partiti_completi[code] for code in le_reg.classes_]

formula = "target_num ~ C(D01) + eta_classe + scol"
model = smf.mnlogit(formula, data=data_reg)
results = model.fit(maxiter=100, disp=False)

# Conversione del summary in testo per rinominare i partiti
summary_text = str(results.summary())

# Sostituiamo target_num=1, target_num=2, ecc. con i nomi reali dei partiti
for idx, nome_partito in enumerate(nomi_classi[1:], start=1):
    summary_text = summary_text.replace(f"target_num={idx}", f"{nome_partito} (vs {nomi_classi[0]})")

print("=== REGRESSIONE LOGISTICA MULTINOMIALE ===")
print(summary_text)

# -------------------------------------------------------------------------
# 3. XGBoost + SHAP (Bar Plot + Beeswarm per TUTTI i Partiti)
# -------------------------------------------------------------------------
partiti_da_includere = [1, 2, 3, 4, 5, 6, 9]
df_xg = df[df['Q10LHb'].isin(partiti_da_includere)].copy()

mappa_colonne = {
    'eta_classe': 'Classe di Età',
    'scol': 'Titolo di Studio',
    'D09': 'Reddito Familiare'
}

df_xg = df_xg.rename(columns=mappa_colonne)
feature_cols = list(mappa_colonne.values())

data_complete = df_xg[feature_cols + ['Q10LHb']].dropna()
X = data_complete[feature_cols]
y_raw = data_complete['Q10LHb']

le = LabelEncoder()
y = le.fit_transform(y_raw)

clf = xgb.XGBClassifier(random_state=42)
clf.fit(X, y)

class_names = [nomi_partiti_completi.get(code, f"Partito_{code}") for code in le.classes_]

explainer = shap.TreeExplainer(clf)
shap_values = explainer(X)

# 1. Grafico Bar Plot globale
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X, class_names=class_names, plot_type="bar", show=False)
plt.title("Importanza Globale delle Feature per Partito")
plt.tight_layout()
plt.show()



# 1. Definizione e creazione della cartella di destinazione
output_dir = r"C:\Progetti\eMatica\AI\DichiarazioniDiVoto\chart"
os.makedirs(output_dir, exist_ok=True)

# 2. Generazione dinamica dei grafici Beeswarm per TUTTI i partiti
for idx, nome_partito in enumerate(class_names):
    # Creazione dell'oggetto Explanation specifico per la singola classe/partito
    partito_shap = shap.Explanation(
        values=shap_values.values[:, :, idx],
        base_values=shap_values.base_values[:, idx],
        data=X.values,
        feature_names=X.columns
    )
    
    plt.figure(figsize=(9, 5))
    shap.plots.beeswarm(partito_shap, show=False)
    plt.title(f"Impatto e Direzione delle Feature per {nome_partito}\n(Rosso = Valore Alto, Blu = Valore Basso)")
    plt.tight_layout()
    
    # Sanificazione del nome del file (sostituisce spazi e caratteri speciali)
    nome_file_pulito = re.sub(r'[^\w\s-]', '', nome_partito).strip().replace(' ', '_')
    file_path = os.path.join(output_dir, f"beeswarm_{nome_file_pulito}.png")
    
    # Salvataggio dell'immagine (dpi=300 per alta risoluzione)
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    print(f"Grafico salvato in: {file_path}")
    plt.show()

import pandas as pd
import numpy as np

# Calcolo del mean(|SHAP value|) per ogni feature e partito
# shap_values.values ha forma: (n_campioni, n_features, n_classi)
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)

# Creazione del DataFrame (righe = Feature, colonne = Partiti)
df_importance = pd.DataFrame(
    mean_abs_shap, 
    index=X.columns, 
    columns=class_names
)

# Aggiunta della colonna di impatto totale globale
df_importance['IMPATTO_MEDIO_TOTALE'] = df_importance.mean(axis=1)
df_importance = df_importance.sort_values(by='IMPATTO_MEDIO_TOTALE', ascending=False)

print("=== IMPORTANZA GLOBALE DELLE FEATURE PER PARTITO ===")
print(df_importance.round(4))


# Tabella per memorizzare l'interpretazione direzionale
direzioni = {}

for idx, nome_partito in enumerate(class_names):
    partito_dir = {}
    for col in X.columns:
        col_idx = X.columns.get_loc(col)
        vals = X[col].values
        shaps = shap_values.values[:, col_idx, idx]
        
        # Dividiamo i dati nei valori Basso (min), Alto (max) e Medio
        q_low = np.percentile(vals, 33)
        q_high = np.percentile(vals, 66)
        
        shap_basso = shaps[vals <= q_low].mean() if len(shaps[vals <= q_low]) > 0 else 0
        shap_alto = shaps[vals >= q_high].mean() if len(shaps[vals >= q_high]) > 0 else 0
        
        diff = shap_alto - shap_basso
        
        # Determina la direzione chiara
        if diff > 0.05:
            profilo = "Favorito da valori ALTI (+)"
        elif diff < -0.05:
            profilo = "Favorito da valori BASSI (-)"
        else:
            profilo = "Bilanciato / Neutro"
            
        partito_dir[col] = f"{profilo} (Diff: {diff:+.2f})"
        
    direzioni[nome_partito] = partito_dir

df_direzione_chiara = pd.DataFrame(direzioni)

print("=== PROFILO DIREZIONALE DEGLI ELETTORI PER PARTITO ===")
print(df_direzione_chiara.T)
#%%
#------------------------------
# TABELLE HEATMAAP
#------------------------------
# -------------------------------------------------------------------------
# 1. Calcolo dei valori numerici di Diff e del Testo Descrittivo
# -------------------------------------------------------------------------
df_diff_num = pd.DataFrame(index=class_names, columns=X.columns, dtype=float)
df_text = pd.DataFrame(index=class_names, columns=X.columns)

for idx, nome_partito in enumerate(class_names):
    for col in X.columns:
        col_idx = X.columns.get_loc(col)
        vals = X[col].values
        shaps = shap_values.values[:, col_idx, idx]
        
        q_low = np.percentile(vals, 33)
        q_high = np.percentile(vals, 66)
        
        shap_basso = shaps[vals <= q_low].mean() if len(shaps[vals <= q_low]) > 0 else 0
        shap_alto = shaps[vals >= q_high].mean() if len(shaps[vals >= q_high]) > 0 else 0
        
        diff = shap_alto - shap_basso
        df_diff_num.loc[nome_partito, col] = diff
        
        # Testo descrittivo per la cella
        if diff > 0.05:
            profilo = "Favorito da valori ALTI (+)"
        elif diff < -0.05:
            profilo = "Favorito da valori BASSI (-)"
        else:
            profilo = "Bilanciato / Neutro"
            
        df_text.loc[nome_partito, col] = f"{profilo}\n(Diff: {diff:+.2f})"

# -------------------------------------------------------------------------
# 2. Generazione della Heatmap Tabellare
# -------------------------------------------------------------------------
plt.figure(figsize=(12, 8))

# Trova il valore massimo assoluto per bilanciare il colore blu-rosso attorno allo zero
v_bound = max(abs(df_diff_num.min().min()), abs(df_diff_num.max().max()))

# Heatmap con seaborn usando annotazioni di testo e mappa colori coolwarm (blu -> bianco -> rosso)
ax = sns.heatmap(
    df_diff_num, 
    annot=df_text, 
    fmt="", 
    cmap="coolwarm", 
    vmin=-v_bound, 
    vmax=v_bound, 
    cbar_kws={'label': 'Valore Diff (SHAP Alto - SHAP Basso)'},
    linewidths=1.5, 
    linecolor='black'
)

plt.title("Profilo Direzionale degli Elettori per Partito\n(Blu = Favorito da valori Bassi, Rosso = Favorito da valori Alti)", fontsize=14, pad=15)
plt.ylabel("Partito", fontsize=12)
plt.xlabel("Caratteristica Socio-Demografica", fontsize=12)
plt.xticks(rotation=0, fontsize=11)
plt.yticks(rotation=0, fontsize=11)

plt.tight_layout()

# -------------------------------------------------------------------------
# 3. Salvataggio dell'immagine nella cartella indicata
# -------------------------------------------------------------------------
output_dir = r"C:\Progetti\eMatica\AI\DichiarazioniDiVoto\chart"
os.makedirs(output_dir, exist_ok=True)

file_path = os.path.join(output_dir, "heatmap_profilo_elettori.png")
plt.savefig(file_path, dpi=300, bbox_inches='tight')
print(f"Tabella Heatmap salvata con successo in: {file_path}")

plt.show()


#%%
#------------------------------
# STATISTICA DESCRITTIVA TRADIZIONALE
#------------------------------
import pandas as pd
import numpy as np

# 1. Definizione e preparazione dei dati tradizionali
partiti_da_includere = [1, 2, 3, 4, 5, 6, 9]
df_trad = df[df['Q10LHb'].isin(partiti_da_includere)].copy()

mappa_colonne = {
    'eta_classe': 'Classe di Età',
    'scol': 'Titolo di Studio',
    'D09': 'Reddito Familiare'
}
df_trad = df_trad.rename(columns=mappa_colonne)
df_trad['Nome_Partito'] = df_trad['Q10LHb'].map(nomi_partiti_completi)

features = list(mappa_colonne.values())
df_clean = df_trad.dropna(subset=features + ['Nome_Partito'])

# -------------------------------------------------------------------------
# A. MEDIE E DEVIAZIONI STANDARD PER PARTITO
# -------------------------------------------------------------------------
# Calcolo Media e Deviazione Standard (Std) per ciascuna variabile socio-demografica
stat_descrittive = df_clean.groupby('Nome_Partito')[features].agg(['mean', 'std'])

# Riorganizzazione della tabella per una lettura chiara
print("=== STATISTICA DESCRITTIVA TRADIZIONALE (MEDIA ± DEV. STD) ===")
tabella_medie_std = pd.DataFrame(index=stat_descrittive.index)

for col in features:
    mean_series = stat_descrittive[col]['mean'].round(2)
    std_series = stat_descrittive[col]['std'].round(2)
    tabella_medie_std[col] = mean_series.astype(str) + " ± " + std_series.astype(str)

print(tabella_medie_std.T)

# -------------------------------------------------------------------------
# B. CORRELAZIONI TRADIZIONALI (Point-Biserial / Pearson)
# -------------------------------------------------------------------------
# Creazione di variabili Dummy (1 se vota il partito, 0 altrimenti)
correlazioni_trad = {}

for partito in df_clean['Nome_Partito'].unique():
    # 1 se l'elettore vota il partito specificato, 0 altrimenti
    y_dummy = (df_clean['Nome_Partito'] == partito).astype(int)
    
    corr_partito = {}
    for col in features:
        corr_partito[col] = df_clean[col].corr(y_dummy)
    
    correlazioni_trad[partito] = corr_partito

df_corr_trad = pd.DataFrame(correlazioni_trad)

print("\n=== CORRELAZIONE TRADIZIONALE (Pearson tra Variable e Voto Partito) ===")
print(df_corr_trad.round(3))
# %%
import warnings
from pgmpy.estimators import PC
import networkx as nx
import matplotlib.pyplot as plt

# Silenziamo i warning statistici non critici
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# 1. Mappatura etichette
mappa_etichette = {
    'eta_classe': 'Classe di Età',
    'scol': 'Titolo di Studio',
    'D09': 'Reddito Familiare',
    'Q10LHb': 'Scelta di Voto'
}

cols_causal = list(mappa_etichette.keys())
cols_esistenti = [col for col in cols_causal if col in df.columns]

# Preparazione del DataFrame
df_causal = df[cols_esistenti].dropna().astype('int64')
df_causal = df_causal.rename(columns=mappa_etichette)

# 2. Definizione rigorosa dei vincoli causali (BLACK_LIST)
# Escludiamo tutte le direzioni impossibili o illogiche
black_list = [
    # La Scelta di Voto NON può causare nulla
    ('Scelta di Voto', 'Classe di Età'),
    ('Scelta di Voto', 'Reddito Familiare'),
    ('Scelta di Voto', 'Titolo di Studio'),
    
    # L'Età è una variabile esogena (niente può causare l'Età)
    ('Reddito Familiare', 'Classe di Età'),
    ('Titolo di Studio', 'Classe di Età'),
    
    # Il Reddito non può modificare il Titolo di Studio già conseguito in passato
    ('Reddito Familiare', 'Titolo di Studio')
]

# 3. Inizializzazione ed esecuzione dell'algoritmo PC con vincoli
c = PC(df_causal)

estimated_dag = c.estimate(
    variant='stable', 
    ci_test='chi_square', 
    significance_level=0.05,
    black_list=black_list,  # Blocco delle direzioni impossibili
    show_progress=False
)

# 4. Visualizzazione del DAG
G = nx.DiGraph(estimated_dag.edges())

# Garantiamo la presenza di tutti i nodi nel grafico
tutti_i_nodi = [mappa_etichette[col] for col in cols_esistenti]
G.add_nodes_from(tutti_i_nodi)

plt.figure(figsize=(10, 6))
pos = nx.spring_layout(G, seed=42)  # Disposizione grafica stabile

nx.draw_networkx(
    G, 
    pos=pos,
    with_labels=True, 
    node_color='lightblue', 
    node_size=4000, 
    font_size=9, 
    font_weight='bold',
    arrowsize=20,
    edge_color='gray'
)

plt.title("Mappa Causale Stimata (DAG) con Vincoli Temporali e Logici")
plt.axis('off')
plt.tight_layout()
plt.show()
# %%
