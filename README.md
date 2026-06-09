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
## Resultados principais
O relatório compara seleções de features e desempenho de classificação entre os dois datasets.
## Desempenho por método
| Dataset | Método | Acurácia | AUC |
|---|---|---|---|
| Original | Informação Mútua | 1.0000 | 1.0000 |
| Original | Regressão Logística L1 | 1.0000 | 1.0000 |
| Original | Random Forest | 1.0000 | 1.0000 |
| Anonimizado | Informação Mútua | 1.0000 | 1.0000 |
| Anonimizado | Regressão Logística L1 | 1.0000 | 1.0000 |
| Anonimizado | Random Forest | 1.0000 | 1.0000 |
## Gráficos gerados
### Importância das principais características
O gráfico abaixo mostra, para cada método de seleção de features, quais atributos foram considerados mais relevantes no dataset original e no dataset anonimizado.
![Comparação de top features](reports/top_features_comparison.png)
### Desempenho dos modelos
O gráfico abaixo compara a acurácia e a AUC dos modelos treinados com as features selecionadas pelos diferentes algoritmos em cada dataset.
![Comparação de desempenho](reports/model_performance_comparison.png)
## Seleções de features
### Original
- **Informação Mútua**: pao2_fio2_ratio, lactate_mmol, creatinine, ph_arterial, apache_iv, fluids_ml_24h, sofa_score, sirs_criteria, spo2_mean, bicarbonate
- **Regressão Logística L1**: weight_kg, height_cm, hr_mean, hr_max, hr_min, hr_std, sbp_mean, sbp_max, sbp_min, sbp_std
- **Random Forest**: pao2_fio2_ratio, lactate_mmol, creatinine, apache_iv, ph_arterial, sofa_score, fluids_ml_24h, spo2_mean, inr, bicarbonate
### Anonimizado
- **Informação Mútua**: pao2_fio2_ratio, lactate_mmol, creatinine, apache_iv, ph_arterial, fluids_ml_24h, sofa_score, sirs_criteria, spo2_mean, bicarbonate
- **Regressão Logística L1**: weight_kg, height_cm, hr_mean, hr_max, hr_min, hr_std, sbp_mean, sbp_max, sbp_min, sbp_std
- **Random Forest**: pao2_fio2_ratio, lactate_mmol, creatinine, apache_iv, ph_arterial, sofa_score, fluids_ml_24h, spo2_mean, inr, spo2_max
## Conclusão
A comparação mostra se a versão anonimizada do dataset preserva características úteis para a seleção de features e para a tarefa de classificação, mesmo após a anonimização.
A análise deve ser interpretada verificando se os algoritmos escolhem grupos semelhantes de variáveis e se o desempenho de acurácia/AUC permanece compatível.