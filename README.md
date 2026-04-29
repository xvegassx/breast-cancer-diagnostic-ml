# Classificação Diagnóstica de Neoplasias Mamárias

Olá! Sou **Larissa Oliveira Nunes**, estudante do 5º ano de **Farmácia na Unicesumar**. Este projeto faz parte dos meus estudos em Bioinformática e Ciência de Dados Aplicada à Saúde, onde busco integrar o conhecimento clínico farmacêutico com algoritmos de Machine Learning.

## Objetivo do Projeto
O objetivo deste trabalho é desenvolver um modelo de classificação capaz de diferenciar tumores mamários entre **Malignos** e **Benignos**. O foco principal não é apenas a acurácia geral, mas sim a **Sensibilidade Clínica (Recall)**.

## Visão Clínica e Ética
Na área da saúde, o custo de um erro é assimétrico. Por isso, este projeto foi estruturado sob os seguintes pilares éticos:

* **Minimização de Falsos Negativos:** É preferível gerar um Falso Positivo (levar a um exame complementar) do que um Falso Negativo (deixar um paciente doente sem diagnóstico).
* **Sensibilidade (Recall):** Otimizamos o modelo para garantir que o maior número possível de casos malignos seja identificado.
* **Suporte à Decisão:** O modelo serve como uma ferramenta de triagem para auxiliar profissionais de análises clínicas e patologistas.

## Tecnologias e Metodologia
- **Linguagem:** Python
- **Bibliotecas:** Pandas (Tratamento de dados), Scikit-learn (Machine Learning), Seaborn/Matplotlib (Visualização).
- **Processamento:** Utilização de `StandardScaler` para padronização das características celulares (como área, perímetro e textura).
- **Modelo:** Regressão Logística (Logistic Regression) para predição de probabilidades diagnósticas.

## Principais Análises
- **Matriz de Confusão:** Avaliação detalhada dos acertos e erros do modelo.
- **Análise de Outliers:** Identificação de casos atípicos baseados na regra do IQR (Interquartile Range).
- **Correlação:** Estudo das variáveis morfológicas que mais impactam no diagnóstico.

---
**Isenção de Responsabilidade:** Este é um projeto acadêmico de estudo e não deve ser utilizado para fins de diagnóstico médico real.
