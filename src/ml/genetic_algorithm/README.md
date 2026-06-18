# 🧬 Otimização com Algoritmo Genético

## 🎯 Objetivo

A etapa de Algoritmo Genético tem como objetivo otimizar os hiperparâmetros dos modelos de diagnóstico desenvolvidos no pipeline de Machine Learning.

Essa otimização busca encontrar combinações de parâmetros capazes de melhorar o desempenho dos modelos, principalmente considerando métricas relevantes para o contexto médico, como **F1-score** e **recall**.

---

## 📊 Problema

Classificação binária de tumores:

- 0 → Benigno
- 1 → Maligno

Como o projeto está inserido em um cenário de saúde, a otimização considera especialmente a necessidade de reduzir erros críticos, como falsos negativos.

---

## 🔄 Pipeline adotado

O pipeline foi expandido para comparar duas estratégias de otimização:

EDA → Preprocessing → Tuning GridSearchCV → Genetic Algorithm → Modeling → Evaluation → Explainability

A etapa de Algoritmo Genético é executada após o pré-processamento e antes da avaliação final dos modelos.

O projeto mantém os resultados separados em:

- `tuning_results` → melhores modelos encontrados via GridSearchCV
- `genetic_results` → melhores modelos encontrados via Algoritmo Genético
- `genetic_experiment_results` → histórico completo dos experimentos genéticos

Essa separação permite comparar diretamente o desempenho dos modelos otimizados por GridSearchCV com os modelos otimizados por Algoritmo Genético.

---

## 🧬 Representação dos indivíduos

Cada indivíduo do Algoritmo Genético representa uma combinação de hiperparâmetros de um modelo.

Exemplo de indivíduo para Random Forest:

```python
{
    "n_estimators": 300,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "criterion": "gini"
}
```

## 🧩 Espaço de busca

O espaço de busca define quais valores podem ser utilizados pelos genes de cada modelo.

Foram definidos espaços de busca para:

### 🔹 1. K-Nearest Neighbors (KNN)
- n_neighbors
- weights
- metric
- p

O KNN utiliza os dados normalizados, pois é um algoritmo baseado em distância.

### 🔹 2. Regressão Logística
- C
- solver
- l1_ratio
- max_iter
- class_weight

A Regressão Logística também utiliza dados normalizados, pois é sensível à escala das variáveis.

### 🔹 3. Random Forest
- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf
- criterion
- max_features
- class_weight

O Random Forest trabalha com os dados não normalizados, pois modelos baseados em árvores não dependem da escala das variáveis.

## ⚙️ Operadores genéticos

O Algoritmo Genético foi implementado utilizando os seguintes operadores:

### 🔹 Seleção

Foi utilizada seleção por torneio.

Nesse processo, alguns indivíduos são sorteados da população e o indivíduo com maior fitness é selecionado como pai.

Essa estratégia favorece indivíduos com melhor desempenho, mas ainda mantém diversidade na população.

### 🔹 Crossover

Foi utilizado crossover uniforme.

Nesse processo, cada gene do filho pode ser herdado de um dos dois pais, permitindo combinar características de indivíduos com bom desempenho.

Exemplo:
```python
pai_1 = {
    "n_estimators": 100,
    "max_depth": 10
}

pai_2 = {
    "n_estimators": 300,
    "max_depth": 5
}

filho = {
    "n_estimators": 300,
    "max_depth": 10
}
```

### 🔹 Mutação
A mutação altera genes de forma aleatória, respeitando os valores possíveis definidos no espaço de busca.

Esse processo evita que o algoritmo fique preso em combinações muito semelhantes e ajuda a explorar novas soluções.

### 🔹 Fitness
A função fitness foi definida com base nas métricas de desempenho dos modelos.

Como o projeto está relacionado ao diagnóstico médico, a métrica principal considerada foi o F1-score, mantendo também peso relevante para o recall.

A fórmula utilizada foi:
```python
fitness = (
    0.55 * f1_score
    + 0.35 * recall
    + 0.10 * accuracy
)
```
Essa escolha busca equilibrar:
- capacidade geral de acerto;
- identificação correta de casos malignos;
- equilíbrio entre precisão e recall.

## 🧪 Experimentos realizados
Foram realizados três experimentos com diferentes configurações do Algoritmo Genético.

### 🔹 Experimento 1
- População: 10
- Gerações: 10
- Tamanho do torneio: 3
- Taxa de crossover: 0.80
- Taxa de mutação: 0.10

### 🔹 Experimento 2
- População: 20
- Gerações: 15
- Tamanho do torneio: 3
- Taxa de crossover: 0.80
- Taxa de mutação: 0.20

### 🔹 Experimento 3
- População: 30
- Gerações: 20
- Tamanho do torneio: 5
- Taxa de crossover: 0.70
- Taxa de mutação: 0.30

## 📈 Avaliação dos experimentos
Durante a execução, são registrados:

- melhor fitness por geração;
- melhores hiperparâmetros encontrados;
- métricas do melhor indivíduo;
- histórico dos experimentos;
- tempo de execução das etapas;
- comparação com os modelos otimizados via GridSearchCV.

Os resultados são utilizados posteriormente na etapa de avaliação para gerar gráficos e arquivos de comparação.

## 📊 Artefatos gerados

A etapa de avaliação gera artefatos relacionados ao Algoritmo Genético, como:
```
resources/outputs/graphs/evaluation/genetic_algorithm_fitness_evolution.png
resources/outputs/graphs/evaluation/optimization_method_f1_comparison.png
resources/outputs/graphs/evaluation/genetic_algorithm_best_params.csv
```

Esses arquivos permitem analisar:

- evolução do fitness ao longo das gerações;
- comparação entre GridSearchCV e Algoritmo Genético;
- melhores hiperparâmetros encontrados pelo GA.

## 📋 Monitoramento e logging
A etapa de Algoritmo Genético possui logging para acompanhar:

- início e fim dos experimentos;
- modelo avaliado;
- configurações utilizadas;
- melhor score encontrado;
- melhores parâmetros;
- evolução das gerações;
- tempo de execução.

Os logs são armazenados em:
```
resources/outputs/logs/
```

Esse monitoramento permite rastrear o desempenho dos experimentos e justificar as decisões tomadas durante a otimização.

## 🧠 Análise esperada
O Algoritmo Genético permite explorar combinações de hiperparâmetros de forma evolutiva, sem testar obrigatoriamente todas as combinações possíveis.

Em comparação com o GridSearchCV, o GA pode ser vantajoso quando o espaço de busca é maior, pois utiliza seleção, cruzamento e mutação para buscar boas soluções ao longo das gerações.

Mesmo quando o desempenho final é semelhante ao GridSearchCV, o Algoritmo Genético demonstra uma estratégia alternativa de otimização e permite observar o processo de convergência dos modelos.

## ⚠️ Limitações
- O resultado pode variar conforme a população inicial
- Espaços de busca pequenos podem limitar os ganhos do GA
- O tempo de execução aumenta com populações maiores e mais gerações
- O modelo não substitui avaliação médica profissional
- O dataset utilizado é relativamente pequeno

## 📌 Conclusão
A etapa de Algoritmo Genético adiciona ao projeto uma estratégia evolutiva para otimização de hiperparâmetros.

Foram implementados os principais componentes de um GA:

- codificação dos genes;
- população;
- seleção por torneio;
- crossover uniforme;
- mutação;
- função fitness;
- múltiplos experimentos;
- comparação com GridSearchCV.

Com isso, o projeto atende ao requisito de otimização via Algoritmos Genéticos e fornece base para análise comparativa entre diferentes estratégias de ajuste de modelos.

## ▶️ Execução

Para executar o pipeline completo:
````bash
python -m src.main --mode ml
````