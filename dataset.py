import numpy as np
import pandas as pd

targets = ["receita_em_reais"]


def demo():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        rng.normal(size=(600, 3)),
        columns="tempo_de_experiencia numero_de_vendas fator_sazonal".split(),
    )
    score = df.eval(
        "4000+200*tempo_de_experiencia+300*numero_de_vendas+400*fator_sazonal*numero_de_vendas"
    ) + rng.normal(0, 55, len(df))
    df["receita_em_reais"] = score
    return df


def load(path=None):
    df = pd.read_csv(path) if path else demo()
    df = df.dropna(subset=targets).drop_duplicates()
    x = df.drop(columns=targets)
    y = df[targets] if len(targets) > 1 else df[targets[0]]
    return x, y
