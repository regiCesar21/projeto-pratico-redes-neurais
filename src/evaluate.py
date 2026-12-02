"""Avaliação dos checkpoints no conjunto de teste (Parte 3).

- Principal: AUC-ROC macro no teste.
- AUC-ROC e F1 por classe; o limiar de cada classe é o que maximiza o F1 na validação.
- Matriz de confusão por classe (cada classe é um problema binário).

As probabilidades de validação e teste de cada execução ficam em results/predicoes/,
para reuso no Grad-CAM (escolha de acertos e erros).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score

from . import data as D
from .models import MODELOS, criar_modelo
from .train import SEMENTES, escolher_dispositivo, prever

CLASSES = D.CLASSES


def carregar_modelo(nome, semente, pasta="results", dispositivo=None):
    """Recria o modelo e carrega o melhor checkpoint do treino."""
    dispositivo = dispositivo or escolher_dispositivo()
    ckpt = torch.load(Path(pasta) / "checkpoints" / f"{nome}_s{semente}.pt", map_location=dispositivo)
    modelo = criar_modelo(nome).to(dispositivo)
    modelo.load_state_dict(ckpt["state_dict"])
    return modelo.eval(), ckpt


def sigmoide(logits):
    return 1.0 / (1.0 + np.exp(-logits))


def obter_predicoes(nome, semente, conj, pasta="results", dispositivo=None, refazer=False):
    """Probabilidades de validação e teste de uma execução (com cache em results/predicoes/)."""
    caminho = Path(pasta) / "predicoes" / f"{nome}_s{semente}.npz"
    if caminho.exists() and not refazer:
        z = np.load(caminho)
        return z["prob_val"], z["prob_teste"]
    dispositivo = dispositivo or escolher_dispositivo()
    modelo, _ = carregar_modelo(nome, semente, pasta, dispositivo)
    prob_val = sigmoide(prever(modelo, conj["X_val"], dispositivo))
    prob_teste = sigmoide(prever(modelo, conj["X_teste"], dispositivo))
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(caminho, prob_val=prob_val, prob_teste=prob_teste,
                        ids_val=conj["ids_val"], ids_teste=conj["ids_teste"])
    return prob_val, prob_teste


def escolher_limiares(y_val, prob_val):
    """Para cada classe, o limiar que maximiza o F1 na validação."""
    limiares = np.zeros(y_val.shape[1], dtype=np.float64)
    for j in range(y_val.shape[1]):
        precisao, revocacao, cortes = precision_recall_curve(y_val[:, j], prob_val[:, j])
        f1 = 2 * precisao * revocacao / np.clip(precisao + revocacao, 1e-12, None)
        limiares[j] = cortes[np.argmax(f1[:-1])]  # o último ponto da curva não tem limiar
    return limiares


def confusao_por_classe(y, pred):
    """Contagens VN, FP, FN, VP por classe: array (n_classes, 4)."""
    y, pred = y.astype(bool), pred.astype(bool)
    return np.stack([(~y & ~pred).sum(0), (~y & pred).sum(0), (y & ~pred).sum(0), (y & pred).sum(0)], axis=1)


def avaliar_execucao(nome, semente, conj, pasta="results", dispositivo=None):
    """Métricas de uma execução. Devolve (linha de métricas, linhas da matriz de confusão)."""
    prob_val, prob_teste = obter_predicoes(nome, semente, conj, pasta, dispositivo)
    y_val, y_teste = conj["y_val"], conj["y_teste"]

    limiares = escolher_limiares(y_val, prob_val)
    pred_teste = prob_teste >= limiares
    auc_classe = roc_auc_score(y_teste, prob_teste, average=None)
    f1_classe = f1_score(y_teste, pred_teste, average=None, zero_division=0)
    conf = confusao_por_classe(y_teste, pred_teste)

    linha = {
        "modelo": nome, "semente": semente,
        "auc_macro_val": float(roc_auc_score(y_val, prob_val, average="macro")),
        "auc_macro_teste": float(np.mean(auc_classe)),
        "f1_macro_teste": float(np.mean(f1_classe)),
    }
    confusoes = []
    for j, c in enumerate(CLASSES):
        linha[f"auc_{c}"] = float(auc_classe[j])
        linha[f"f1_{c}"] = float(f1_classe[j])
        linha[f"limiar_{c}"] = float(limiares[j])
        vn, fp, fn, vp = (int(v) for v in conf[j])
        confusoes.append({"modelo": nome, "semente": semente, "classe": c, "VN": vn, "FP": fp, "FN": fn, "VP": vp,
                          "sensibilidade": vp / (vp + fn), "especificidade": vn / (vn + fp),
                          "precisao": vp / max(vp + fp, 1)})
    return linha, confusoes


def avaliar_tudo(data_dir="data", pasta="results", modelos=None, sementes=SEMENTES):
    """Avalia todas as execuções e salva os CSVs de avaliação em 'pasta'."""
    pasta = Path(pasta)
    dispositivo = escolher_dispositivo()
    conj = D.carregar_conjuntos(data_dir)
    linhas, confusoes = [], []
    for nome in modelos or list(MODELOS):
        for semente in sementes:
            linha, conf = avaliar_execucao(nome, semente, conj, pasta, dispositivo)
            linhas.append(linha)
            confusoes += conf
    por_execucao = pd.DataFrame(linhas)
    confusao = pd.DataFrame(confusoes)
    resumo = resumir(por_execucao)
    por_execucao.to_csv(pasta / "avaliacao_por_execucao.csv", index=False)
    confusao.to_csv(pasta / "avaliacao_confusao.csv", index=False)
    resumo.to_csv(pasta / "avaliacao_resumo.csv")
    return por_execucao, resumo, confusao


def resumir(por_execucao):
    """Média e desvio (amostral) entre sementes, por modelo, para as métricas de teste."""
    metricas = [c for c in por_execucao.columns if c.startswith(("auc_", "f1_"))]
    g = por_execucao.groupby("modelo", sort=False)[metricas]
    media, desvio = g.mean().add_suffix("_media"), g.std().add_suffix("_desvio")
    colunas = [f"{m}_{s}" for m in metricas for s in ("media", "desvio")]
    return pd.concat([media, desvio], axis=1)[colunas]


if __name__ == "__main__":
    _, resumo, _ = avaliar_tudo()
    print(resumo.filter(like="macro").round(4).to_string())


def bootstrap_auc(conj, pasta="results", modelos=None, sementes=SEMENTES, n=1000, semente=0):
    """Bootstrap da AUC-ROC macro no teste, reamostrando exames com reposição.

    Em cada reamostra, a AUC macro de um modelo é a média das AUCs das suas sementes.
    As mesmas reamostras são usadas para todos os modelos, então as diferenças são pareadas.
    Devolve um DataFrame (n reamostras x modelos).
    """
    modelos = modelos or list(MODELOS)
    y = conj["y_teste"]
    probs = {(m, s): obter_predicoes(m, s, conj, pasta)[1] for m in modelos for s in sementes}
    rng = np.random.default_rng(semente)
    linhas = []
    while len(linhas) < n:
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if (yb.sum(axis=0) == 0).any():  # reamostra sem positivos de alguma classe: descarta
            continue
        linhas.append({m: np.mean([roc_auc_score(yb, probs[(m, s)][idx], average="macro") for s in sementes])
                       for m in modelos})
    return pd.DataFrame(linhas)


def resumo_bootstrap(amostras, pares):
    """Intervalos de 95% (percentis 2,5 e 97,5) por modelo e para as diferenças pareadas."""
    q = lambda v: np.percentile(v, [2.5, 97.5])
    por_modelo = pd.DataFrame([{"modelo": m, "media": amostras[m].mean(), "ic95_inf": q(amostras[m])[0],
                                "ic95_sup": q(amostras[m])[1]} for m in amostras.columns]).set_index("modelo")
    difs = []
    for a, b in pares:
        d = amostras[a] - amostras[b]
        difs.append({"comparacao": f"{a} - {b}", "diferenca_media": d.mean(), "ic95_inf": q(d)[0], "ic95_sup": q(d)[1],
                     "fracao_reamostras_positivas": float((d > 0).mean())})
    return por_modelo, pd.DataFrame(difs).set_index("comparacao")
