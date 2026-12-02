"""Carregamento e pré-processamento do PTB-XL (versão 100 Hz, 5 superclasses).

Segue o protocolo do projeto:
- rótulos multirrótulo via scp_statements.csv (diagnostic == 1);
- exames sem superclasse são removidos;
- divisão por paciente com strat_fold: 1-8 treino, 9 validação, 10 teste;
- padronização por derivação com média e desvio só do treino;
- sem filtragem do sinal.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
DERIVACOES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FOLDS_TREINO = list(range(1, 9))
FOLD_VAL = 9
FOLD_TESTE = 10


def encontrar_raiz(data_dir="data"):
    """Acha a pasta do PTB-XL (a que contém ptbxl_database.csv) dentro de data_dir."""
    data_dir = Path(data_dir)
    achados = sorted(data_dir.rglob("ptbxl_database.csv"))
    if not achados:
        raise FileNotFoundError(f"ptbxl_database.csv não encontrado em {data_dir.resolve()}")
    return achados[0].parent


def carregar_metadados(raiz):
    """Lê ptbxl_database.csv e adiciona a coluna 'superclasses' (lista ordenada como CLASSES)."""
    raiz = Path(raiz)
    df = pd.read_csv(raiz / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    scp = pd.read_csv(raiz / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]
    mapa = scp["diagnostic_class"].to_dict()

    def para_superclasses(codigos):
        presentes = {mapa[c] for c in codigos if c in mapa}
        return [c for c in CLASSES if c in presentes]

    df["superclasses"] = df["scp_codes"].apply(para_superclasses)
    return df


def rotulos_multirrotulo(df):
    """Matriz binária (n_exames, 5) na ordem de CLASSES."""
    y = np.zeros((len(df), len(CLASSES)), dtype=np.float32)
    for i, classes in enumerate(df["superclasses"]):
        for c in classes:
            y[i, CLASSES.index(c)] = 1.0
    return y


def carregar_sinais(df, raiz, cache=None):
    """Lê os sinais de 100 Hz: array (n_exames, 1000, 12), float32, em mV.

    Se 'cache' for dado, guarda/reusa o array completo (todos os exames de df,
    na ordem de df) em disco, junto com os ecg_id para conferência.
    """
    raiz = Path(raiz)
    if cache is not None:
        cache = Path(cache)
        cache_ids = cache.with_name(cache.stem + "_ids.npy")
        if cache.exists() and cache_ids.exists():
            ids = np.load(cache_ids)
            if np.array_equal(ids, df.index.to_numpy()):
                return np.load(cache)

    X = np.empty((len(df), 1000, 12), dtype=np.float32)
    for i, arquivo in enumerate(df["filename_lr"]):
        sinal, meta = wfdb.rdsamp(str(raiz / arquivo))
        assert sinal.shape == (1000, 12), (arquivo, sinal.shape)
        # os arquivos gravam "AVR/AVL/AVF" em maiúsculas; a ordem é o que importa
        assert [s.upper() for s in meta["sig_name"]] == [d.upper() for d in DERIVACOES], (arquivo, meta["sig_name"])
        X[i] = sinal

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, X)
        np.save(cache_ids, df.index.to_numpy())
    return X


def mascaras_divisao(df):
    """Máscaras booleanas de treino, validação e teste a partir de strat_fold."""
    fold = df["strat_fold"].to_numpy()
    return {
        "treino": np.isin(fold, FOLDS_TREINO),
        "val": fold == FOLD_VAL,
        "teste": fold == FOLD_TESTE,
    }


def estatisticas_treino(X_treino):
    """Média e desvio por derivação, calculados só no treino. Formato (12,)."""
    media = X_treino.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    desvio = X_treino.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    return media, desvio


def padronizar(X, media, desvio):
    return (X - media) / desvio


def pos_weight(y_treino):
    """negativos/positivos por classe no treino (para BCEWithLogitsLoss)."""
    positivos = y_treino.sum(axis=0)
    return ((len(y_treino) - positivos) / positivos).astype(np.float32)


def carregar_conjuntos(data_dir="data", subconjunto=None, semente=0):
    """Pipeline completo. Devolve um dicionário com X/y padronizados por conjunto.

    X fica no formato (n, 1000, 12); cada modelo reorganiza como precisar.
    'subconjunto' (ex.: 0.05) sorteia uma fração do treino para testes rápidos;
    a média e o desvio continuam vindo do treino completo.
    """
    data_dir = Path(data_dir)
    raiz = encontrar_raiz(data_dir)
    df_todos = carregar_metadados(raiz)
    X_todos = carregar_sinais(df_todos, raiz, cache=data_dir / "X_100hz.npy")

    com_rotulo = (df_todos["superclasses"].apply(len) > 0).to_numpy()
    df = df_todos[com_rotulo]
    X = X_todos[com_rotulo]
    y = rotulos_multirrotulo(df)

    mascaras = mascaras_divisao(df)
    media, desvio = estatisticas_treino(X[mascaras["treino"]])

    saida = {"classes": CLASSES, "media": media, "desvio": desvio}
    for nome, m in mascaras.items():
        saida[f"X_{nome}"] = padronizar(X[m], media, desvio)
        saida[f"y_{nome}"] = y[m]
        saida[f"ids_{nome}"] = df.index.to_numpy()[m]
    saida["pos_weight"] = pos_weight(saida["y_treino"])

    if subconjunto is not None:
        rng = np.random.default_rng(semente)
        n = len(saida["X_treino"])
        idx = np.sort(rng.choice(n, size=max(1, int(n * subconjunto)), replace=False))
        for chave in ("X_treino", "y_treino", "ids_treino"):
            saida[chave] = saida[chave][idx]
    return saida
