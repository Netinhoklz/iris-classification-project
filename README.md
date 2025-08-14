# Classificação de Espécies de Flores Íris com Machine Learning

Este projeto demonstra um fluxo de trabalho completo de Machine Learning para um problema de classificação, utilizando o famoso dataset "Iris". O objetivo é construir um modelo capaz de classificar as espécies de flores Íris (Setosa, Versicolor e Virginica) com base em suas características morfológicas (comprimento e largura da sépala e da pétala).

O notebook explora desde a análise e tratamento dos dados até o treinamento, comparação e otimização de múltiplos modelos de classificação, culminando na escolha e avaliação aprofundada do **Linear Discriminant Analysis (LDA)** como o modelo final.

![Iris Dataset](https://www.embedded-robotics.com/wp-content/uploads/2022/01/Iris-Dataset-Classification.png)

## 📂 Estrutura do Projeto

O projeto está organizado nas seguintes etapas, conforme apresentado no notebook:

1.  **Análise Exploratória de Dados (EDA):**
    *   Verificação de valores nulos.
    *   Análise estatística descritiva das features.
    *   Visualização da distribuição dos dados com histogramas.
    *   Análise estratificada por espécie usando gráficos de dispersão (pair plots) para identificar relações e separabilidade das classes.

2.  **Pré-processamento e Tratamento dos Dados:**
    *   **Remoção de Outliers:** Utilização do método de Intervalo Interquartil (IQR) de forma estratificada para cada espécie, garantindo a remoção de anomalias sem prejudicar a representação de cada classe.
    *   **Padronização:** Aplicação do `StandardScaler` para normalizar as features, colocando-as na mesma escala.
    *   **Balanceamento de Classes:** Uso do `RandomUnderSampler` para garantir que todas as espécies tivessem o mesmo número de amostras após a remoção de outliers, evitando viés no treinamento do modelo.
    *   **Codificação do Alvo:** Conversão das classes de texto (e.g., 'setosa') para valores numéricos com `LabelEncoder`.

3.  **Treinamento e Comparação de Modelos (AutoML):**
    *   Utilização da biblioteca `PyCaret` para treinar e comparar rapidamente 15 modelos de classificação diferentes, avaliando suas performances com métricas como Acurácia, AUC, F1-Score, etc.

4.  **Aprofundamento e Otimização do Modelo (LDA):**
    *   Com base nos resultados do AutoML, o modelo **Linear Discriminant Analysis (LDA)** foi selecionado por apresentar a melhor performance.
    *   Aplicação de `GridSearchCV` com validação cruzada (`RepeatedStratifiedKFold`) para encontrar os melhores hiperparâmetros para o modelo LDA.

5.  **Avaliação do Modelo Final:**
    *   Análise detalhada das métricas de performance (precisão, recall, F1-score) no conjunto de teste.
    *   Visualização da matriz de confusão para entender os acertos e erros do modelo.

6.  **Salvando o Modelo:**
    *   O modelo final, treinado e otimizado, foi salvo em um arquivo `.joblib` para que possa ser facilmente carregado e utilizado em outras aplicações.

## 🛠️ Tecnologias Utilizadas

*   **Linguagem:** Python 3
*   **Bibliotecas Principais:**
    *   Pandas e NumPy para manipulação de dados.
    *   Matplotlib, Seaborn e Plotly para visualização de dados.
    *   Scikit-learn para pré-processamento, modelagem e avaliação.
    *   PyCaret para experimentação com AutoML.
    *   Imbalanced-learn para técnicas de balanceamento de dados.
    *   Joblib para serialização do modelo.

## ⚙️ Instalação e Configuração

Para executar este projeto localmente, siga os passos abaixo:

1.  **Clone o repositório:**
    ```bash
    git clone https://github.com/SEU-USUARIO/NOME-DO-REPOSITORIO.git
    cd NOME-DO-REPOSITORIO
    ```

2.  **Crie e ative um ambiente virtual (recomendado):**
    ```bash
    # Para Linux/macOS
    python3 -m venv venv
    source venv/bin/activate

    # Para Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Instale as dependências:**
    Crie um arquivo chamado `requirements.txt` com o seguinte conteúdo:
    ```txt
    pandas
    numpy
    matplotlib
    seaborn
    scikit-learn
    plotly
    pycaret
    imbalanced-learn
    joblib
    ```
    Em seguida, instale os pacotes com o comando:
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Como Executar

1.  Após instalar as dependências, inicie o Jupyter Notebook:
    ```bash
    jupyter notebook
    ```
2.  Abra o arquivo `.ipynb` do projeto no seu navegador.
3.  Execute as células do notebook em ordem para reproduzir todo o processo.

## 📊 Seleção do Modelo e Resultados

Para a seleção do modelo pegamos o que deu maior scores de validação cruzada no GridSearch do Linear Discriminant Analysis (LDA) e Naive Bayes. 

| Modelo                          | Acurácia Conj. Test| Media Score GridSearchCV |
| ------------------------------- | -------- | -------- |
| **Linear Discriminant Analysis**  | **100%** | **96,41%** |
| Naive Bayes                     | 95%   | 0.9559   |


Com base nesses resultados promissores, o modelo **Linear Discriminant Analysis (LDA)** foi escolhido para uma otimização mais aprofundada com `GridSearchCV`. Após o ajuste de hiperparâmetros, o modelo final alcançou uma **performance perfeita no conjunto de teste**, com **100% de acurácia, precisão e recall** para todas as classes, como pode ser visto na matriz de confusão.

O modelo treinado e otimizado foi salvo no arquivo `lineardiscriminantanalysis.joblib`.

## ✅ Conclusão

O projeto demonstrou com sucesso a aplicação de um pipeline de Machine Learning robusto. A análise cuidadosa, o pré-processamento adequado dos dados e a experimentação sistemática de modelos permitiram a construção de um classificador de alta precisão para o dataset Iris. A escolha do **Linear Discriminant Analysis** provou ser extremamente eficaz para este problema, resultando em um modelo final com performance excepcional.
