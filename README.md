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
