import numpy as np
import pandas as pd

from .domain import targets, split_observations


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
    return split_observations(df)
