import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings

import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def carregar_dados_treino(caminho_arquivo):
    print(f"Carregando dados de: {caminho_arquivo}")
    dados = pd.read_csv(caminho_arquivo, header=None)
    
    # Colunas 3, 4, 5 (índices) para X
    X = dados.iloc[:, 3:6]
    X.columns = ['qPA', 'pulso', 'respiracao']
    
    # Coluna 7 (índice) para y
    y = dados.iloc[:, 7]
    y.name = 'classe'
    
    print("Dados carregados com sucesso.")
    return X, y

# --- 1. Carregar e Dividir os Dados ---
arquivo_treino = 'treino_sinais_vitais_com_label.txt'
X, y = carregar_dados_treino(arquivo_treino)

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# --- 2. Normalizar os Dados para a Rede Neural ---
print("\nNormalizando dados para a Rede Neural...")
scaler = StandardScaler()
X_treino_scaled = scaler.fit_transform(X_treino)
X_teste_scaled = scaler.transform(X_teste)
print("Dados normalizados.")

# --- 3. Tuning Árvore de Decisão (C4.5) ---
print("\n" + "=" * 30)
print("Iniciando Tuning (GridSearchCV) para a Árvore de Decisão...")


# Grade de parâmetros para a Árvore de Decisão
param_grid_dt = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [5, 10, 15, 20, None] 
}

grid_search_dt = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    param_grid=param_grid_dt,
    cv=5, # 5-fold cross-validation
    scoring='accuracy',
    n_jobs=-1 
)

# Roda o tuning nos dados Não-normalizados
grid_search_dt.fit(X_treino, y_treino)

print("Tuning da Árvore de Decisão Concluído.")
print(f"Melhor Acurácia (CV): {grid_search_dt.best_score_:.4f}")
print(f"Melhores Parâmetros: {grid_search_dt.best_params_}")
best_dt = grid_search_dt.best_estimator_ 


# --- 4. Tuning Random Forest 
print("\n" + "=" * 30)
print("Iniciando Tuning (GridSearchCV) para o Random Forest...")


# Grade de parâmetros para o Random Forest
param_grid_rf = {
    'n_estimators': [100, 200],         
    'max_depth': [10, 20, None],       
    'criterion': ['gini', 'entropy']
}

grid_search_rf = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, class_weight='balanced'),
    param_grid=param_grid_rf,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

# Roda o tuning nos dados não-normalizados
grid_search_rf.fit(X_treino, y_treino)

print("Tuning do Random Forest Concluído.")
print(f"Melhor Acurácia (CV): {grid_search_rf.best_score_:.4f}")
print(f"Melhores Parâmetros: {grid_search_rf.best_params_}")
best_rf = grid_search_rf.best_estimator_ # Salva o melhor modelo


# --- 5. Tuning Rede Neural (MLP) ---
print("\n" + "=" * 30)
print("Iniciando Tuning (GridSearchCV) para a Rede Neural (MLP)...")
print("Isso também pode demorar bastante...")

# Grade de parâmetros para a Rede Neural
param_grid_mlp = {
    'hidden_layer_sizes': [(64, 32), (100, 50)],
    'max_iter': [1000, 1500], 
    'alpha': [0.001, 0.01] 
}

grid_search_mlp = GridSearchCV(
    estimator=MLPClassifier(random_state=42, solver='adam', activation='relu'),
    param_grid=param_grid_mlp,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

# Roda o tuning nos dados normalizados
grid_search_mlp.fit(X_treino_scaled, y_treino)

print("Tuning da Rede Neural Concluído.")
print(f"Melhor Acurácia (CV): {grid_search_mlp.best_score_:.4f}")
print(f"Melhores Parâmetros: {grid_search_mlp.best_params_}")
best_mlp = grid_search_mlp.best_estimator_ 


print("\n" + "=" * 40)
print("   RELATÓRIO DE COMPARAÇÃO FINAL (MODELOS TUNADOS)   ")
print("   Avaliando os melhores modelos no conjunto de Teste   ")
print("=" * 40)

# Labels das classes para os gráficos
target_names = ['Classe 1', 'Classe 2', 'Classe 3', 'Classe 4']

# --- Avaliação da Árvore de Decisão ---
print("\n--- Relatório de Classificação (ÁRVORE DE DECISÃO TUNADA) ---")
y_pred_dt_best = best_dt.predict(X_teste)
print(classification_report(y_teste, y_pred_dt_best, target_names=target_names))

# Plotar Matriz de Confusão
cm_dt = confusion_matrix(y_teste, y_pred_dt_best)
plt.figure(figsize=(8, 6)) 
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', 
            xticklabels=target_names, yticklabels=target_names)
plt.title('Matriz de Confusão - Árvore de Decisão')
plt.xlabel('Classe Prevista')
plt.ylabel('Classe Verdadeira')


# --- Avaliação do Random Forest ---
print("\n--- Relatório de Classificação (RANDOM FOREST TUNADO) ---")
y_pred_rf_best = best_rf.predict(X_teste)
print(classification_report(y_teste, y_pred_rf_best, target_names=target_names))

# Plotar Matriz de Confusão
cm_rf = confusion_matrix(y_teste, y_pred_rf_best)
plt.figure(figsize=(8, 6)) # Cria uma nova figura
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', 
            xticklabels=target_names, yticklabels=target_names)
plt.title('Matriz de Confusão - Random Forest')
plt.xlabel('Classe Prevista')
plt.ylabel('Classe Verdadeira')


# --- Avaliação da Rede Neural (MLP) ---
print("\n--- Relatório de Classificação (REDE NEURAL TUNADA) ---")
y_pred_mlp_best = best_mlp.predict(X_teste_scaled) # Usar dados de teste normalizados
print(classification_report(y_teste, y_pred_mlp_best, target_names=target_names))

# Plotar Matriz de Confusão
cm_mlp = confusion_matrix(y_teste, y_pred_mlp_best)
plt.figure(figsize=(8, 6)) 
sns.heatmap(cm_mlp, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=target_names, yticklabels=target_names)
plt.title('Matriz de Confusão - Rede Neural (MLP)')
plt.xlabel('Classe Prevista')
plt.ylabel('Classe Verdadeira')


# --- Exibir todos os gráficos ---
print("\nExibindo gráficos das Matrizes de Confusão...")
plt.tight_layout()
plt.show() 