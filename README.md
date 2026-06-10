# Anonimização e Seleção de Features
Este repositório compara o desempenho de métodos de seleção de características em um dataset original e em sua versão anonimizada.
## Instruções de execução
1. Ative o ambiente virtual:
```bash
source .venv/bin/activate
```
2. Execute o script de geração de relatório:
```bash
python src/generate_readme.py
```
3. Os gráficos e o README atualizado serão gerados automaticamente.
## Dados usados
- Dataset original: `data/sepsis_icu_synthetic.csv`
- Dataset anonimizado: `anonymization/anonym_sepsis_icu_synthetic.csv`
Os dois datasets mantêm as mesmas colunas; o dataset anonimizado preserva o esquema e altera os valores das colunas exceto o rótulo `sepsis_label`.
## Resultados principais
O relatório compara seleções de features e desempenho de classificação entre os dois datasets.
## Desempenho por método
| Dataset | Método | Acurácia | AUC |
|---|---|---|---|
| Original | Informação Mútua | 1.0000 | 1.0000 |
| Original | Regressão Logística L1 | 1.0000 | 1.0000 |
| Original | Random Forest | 1.0000 | 1.0000 |
| Anonimizado | Informação Mútua | 0.8500 | 0.6333 |
| Anonimizado | Regressão Logística L1 | 0.8507 | 0.6661 |
| Anonimizado | Random Forest | 0.8513 | 0.6215 |
## Gráficos gerados
### Importância das principais características
O gráfico abaixo mostra, para cada método de seleção de features, quais atributos foram considerados mais relevantes no dataset original e no dataset anonimizado.
![Comparação de top features](reports/top_features_comparison.png)
### Desempenho dos modelos
O gráfico abaixo compara a acurácia e a AUC dos modelos treinados com as features selecionadas pelos diferentes algoritmos em cada dataset.
![Comparação de desempenho](reports/model_performance_comparison.png)
## Seleções de features
### Original
- **Informação Mútua**: spo2_mean, spo2_max, respiratory_rate_mean, lactate_mmol, creatinine, ph_arterial, pao2_fio2_ratio, bicarbonate, fluids_ml_24h, sofa_score
- **Regressão Logística L1**: age, weight_kg, height_cm, bmi, hr_mean, hr_max, hr_min, hr_std, sbp_mean, sbp_max
- **Random Forest**: pao2_fio2_ratio, lactate_mmol, creatinine, ph_arterial, fluids_ml_24h, sofa_score, sirs_criteria, apache_iv, spo2_max, spo2_mean
### Anonimizado
- **Informação Mútua**: temp_celsius_max, spo2_mean, spo2_max, respiratory_rate_min, lactate_mmol, pao2_fio2_ratio, bicarbonate, chronic_kidney_disease, atrial_fibrillation, ethnicity_9ca6109bff06
- **Regressão Logística L1**: age, weight_kg, bmi, hr_std, sbp_mean, sbp_max, sbp_min, dbp_mean, dbp_min, temp_celsius_max
- **Random Forest**: pao2_fio2_ratio, antibiotics_24h, dbp_mean, respiratory_rate_max, sirs_criteria, vasopressors_flag, bicarbonate, spo2_min, ph_arterial, weight_kg
## Conclusão
A comparação mostra se a versão anonimizada do dataset preserva características úteis para a seleção de features e para a tarefa de classificação, mesmo após a anonimização.
A análise deve ser interpretada verificando se os algoritmos escolhem grupos semelhantes de variáveis e se o desempenho de acurácia/AUC permanece compatível.