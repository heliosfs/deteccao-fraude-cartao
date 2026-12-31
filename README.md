# Detecção de Fraude em Cartão de Crédito

Projeto prático de classificação em base altamente desbalanceada (`284.807` transações reais, sendo `99,83%` normais e apenas `0,17%` fraudes).

## 1. O Problema e o Desbalanceamento
Em bases desbalanceadas, a acurácia engana: um modelo que responde "não é fraude" para tudo atinge mais de `99,8%` de acurácia sem detectar nenhuma fraude real. Por isso, a avaliação prioriza as métricas da classe `1` (fraude): **Recall** (capturar o máximo de fraudes reais), **Precisão** (evitar bloqueios falsos) e **F1-Score**.

## 2. Preparação dos Dados
- Leitura direta da base via URL pública (`creditcard.csv`), mantendo o repositório leve e dentro do limite do GitHub.
- Transformação logarítmica no valor da transação (`np.log1p(Amount)`) para reduzir assimetria.
- Separação estratificada (`stratify=y`) entre treino (`80%`) e teste (`20%`) para manter a proporção exata de `0,17%` de fraudes.
- Padronização com `StandardScaler` encapsulado em `Pipeline` para evitar vazamento de dados (*data leakage*).

## 3. Comparação entre Modelos (Classe Fraude — Limiar `0.3`)
Todos os modelos foram treinados com compensação de desbalanceamento (`class_weight='balanced'` e `scale_pos_weight`):

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | 0.03 | **0.92** | 0.05 | 0.9705 | 0.7078 |
| **Random Forest** | 0.35 | 0.89 | **0.50** | 0.9773 | 0.7539 |
| **XGBoost** | **0.37** | 0.86 | 0.46 | **0.9772** | **0.8399** |

- O **GridSearchCV** otimizado pelo `recall` selecionou `max_depth=6` e `n_estimators=50` para o Random Forest.

## 4. Limiar de Decisão e Explicabilidade (SHAP)
- **Limiar escolhido (`0.3`):** Reduzir o corte padrão de `0.5` para `0.3` elevou o **Recall** da classe de fraude, priorizando detectar tentativas reais de fraude antes do prejuízo.
- **SHAP:** A análise de valores SHAP mostrou que as variáveis **`V14`**, **`V4`**, **`V12`**, **`V10`** e **`V18`** (além de `Amount_Log`) exercem o maior impacto na probabilidade de uma transação ser marcada como fraude.

## 5. Evoluções em Relação à Aula Base
- Inclusão do **XGBoost** com ajuste automático de peso (`scale_pos_weight`) na comparação direta com Regressão Logística e Random Forest.
- Aplicação do limiar ajustado (`0.3`) diretamente na avaliação comparativa e geração conjunta das curvas **ROC** (`AUC = 0.98`) e **Precisão-Recall** (`AP = 0.84`).
