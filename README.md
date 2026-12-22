# Previsão de Receita de Vendas

Model nonlinear sales revenue with polynomial features and regression.

## Run locally

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python analyze.py
python analyze.py path/to/data.csv
```

The default run uses a reproducible demo dataset. Pass a CSV to replace it. Required target column(s) receita_em_reais. All remaining columns become predictors. Demo features include tempo_de_experiencia numero_de_vendas fator_sazonal.

Results are written to `output/`. Synthetic examples illustrate the technique only. Do not use demo results to make real-world decisions.

## Project structure

Label validation lives in `analysis/domain.py`. The workflow accepts a data source, a training function and a reporting adapter. The CLI connects them and accepts an optional --output directory.

## Verification

Run `python -m unittest discover -s tests` and `python analyze.py` from the repository root.

<!-- fluxo -->
## Análise com dados de demonstração

O modelo combina experiência, volume de vendas e sazonalidade por meio de termos polinomiais. A dispersão em torno da diagonal mostra os erros de previsão.

Execute `python analyze.py` sem argumentos para usar a amostra incluída ou gerada pelo projeto. A execução produz `output/evaluation.png` e grava o resumo em `output/summary.csv`.

**1. Receita observada e estimada**

![Receita observada e estimada](docs/fluxo/1.png)
<!-- /fluxo -->
