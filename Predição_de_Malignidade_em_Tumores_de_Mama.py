import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
data = load_breast_cancer()
#  Usada para carregar um conjunto de dados preexistente sobre câncer de mama.

df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target # 0 = Maligno, 1 = Benigno
# Pega os números puros e colocamos nomes nas colunas para determinar alterações


print(df.columns)
# Verifica a divisão dos 3 grupos (Média, Erro, Pior)


display(df.head())
# Exibe as primeiras 5 linhas do DataFrame para visualizar os dados

df.describe()

# Usamos a tag para padronizar e assim pedimos para que ela pegue tudo, menos a resposta final. Sem normalizar o 0 e 1, apenas as medidas das células. Chamamos isso de X (as características).
scaler = StandardScaler()

# Fit: Ela estuda o X e decora a média e o desvio de cada coluna.
# Transform: Ela aplica a fórmula matemática em cada número. O resultado vai para a variável X_scaled.
X = df.drop('target', axis=1)
X_scaled = scaler.fit_transform(X)

# Como o x_scaled sai da tag como uma lista de números sem nome, usamos pd.DataFrame de novo para colocar os nomes das colunas novamente e colamos a coluna target de volta.
df_scaled = pd.DataFrame(X_scaled, columns=data.feature_names)
df_scaled['target'] = data.target

display(df[['mean area', 'mean smoothness']].head(3))

display(df_scaled[['mean area', 'mean smoothness']].head(3))

display(df_scaled[['mean area', 'mean smoothness']].describe())

import seaborn as sns
import matplotlib.pyplot as plt

# Visualizando Outliers: Comparação Benigno vs Maligno
# -- Usar a 'mean area' pois o tamanho da célula é um forte indicador
plt.figure(figsize=(10, 6))
sns.boxplot(x='target', y='mean area', data=df, palette='Set2')
plt.title('Diagnóstico de Outliers: Área Média por Tipo de Tumor')
plt.xlabel('0 = Maligno | 1 = Benigno')
plt.show()

# Cálculo do Limite Superior (Regra do IQR)
Q1 = df['mean area'].quantile(0.25)
Q3 = df['mean area'].quantile(0.75)
IQR = Q3 - Q1
limite_superior = Q3 + (1.5 * IQR)

# Filtrando os Outliers Matemáticos
outliers_area = df[df['mean area'] > limite_superior]

print(f"RELATÓRIO DE OUTLIERS")
print(f"Limite Superior para 'mean area': {limite_superior:.2f}")
print(f"Total de outliers detectados: {len(outliers_area)}")

# Verificando a importância desses dados
print(f"Desses outliers, quantos são Malignos? {len(outliers_area[outliers_area['target'] == 0])}")

# Cálculo de Proporção (Insights Clínicos)
total = len(outliers_area)
if total > 0:
    malignos = len(outliers_area[outliers_area['target'] == 0])
    porcentagem = (malignos / total) * 100
    print(f"Porcentagem de outliers que são Malignos: {porcentagem:.1f}%")

# Gerar a Matriz de Correlação
plt.figure(figsize=(18, 12))
corr = df.corr()

# Criando o Heatmap
sns.heatmap(corr, annot=False, cmap='RdBu', center=0)
plt.title("Grande Matriz de Correlação (30x30)")
plt.show()

# Adiciona a coluna de diagnóstico para visualizar
df['target'] = data.target

# Escolher 4 variáveis para comparar
features_to_plot = ['mean radius', 'mean texture', 'mean smoothness', 'mean area'] # Minhas escolhas

# Redução de Redundâncias
X_limpo = df.drop(['target', 'mean radius', 'mean perimeter'], axis=1)

plt.figure(figsize=(15, 10))
for i, col in enumerate(features_to_plot):
    plt.subplot(2, 2, i+1)
    sns.histplot(data=df, x=col, hue='target', kde=True, element="step", palette='viridis')
    plt.title(f"Distribuição: {col}")
    plt.legend(labels=['Maligno', 'Benigno'])

plt.tight_layout()
plt.show()
print(X_limpo.columns)

import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(x='target', y='worst perimeter', data=df)
plt.title('Distribuição de Perímetro vs. Diagnóstico')
plt.show()



from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

# 1. Preparação (usando seus dados escalonados)
X = df_scaled.drop('target', axis=1)
y = df_scaled['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Criar um DataFrame com as proporções para facilitar a plotagem
import pandas as pd
import matplotlib.pyplot as plt

df_proporcao = pd.DataFrame({
    'Treino': y_train.value_counts(normalize=True),
    'Teste': y_test.value_counts(normalize=True)
})

# Plotar
df_proporcao.plot(kind='bar', figsize=(8, 5), color=['skyblue', 'salmon'])
plt.title('Distribuição de Classes: Treino vs Teste')
plt.ylabel('Proporção (0.0 a 1.0)')
plt.xticks(rotation=0)
plt.show()


# 2. Treinando o modelo
model = LogisticRegression(max_iter=1000, solver='liblinear') # Added these parameters
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 3. Matriz de Confusão
cm = confusion_matrix(y_test, y_pred)

# Exibição visual da Matriz
plt.figure(figsize=(6,5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Maligno', 'Benigno'])
disp.plot(cmap='Blues')
plt.title('Matriz de Confusão: Diagnóstico de Tumores')
plt.show()

# 4. Relatório Detalhado
print("RELATÓRIO DE CLASSIFICAÇÃO:")
print(classification_report(y_test, y_pred))  
