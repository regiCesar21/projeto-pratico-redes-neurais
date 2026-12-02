"""Laço de treino com o protocolo do projeto, igual para todos os modelos.

Adam (lr 1e-3), lote 64, até 50 épocas, early stopping com paciência 7 pela
AUC-ROC macro na validação, BCEWithLogitsLoss com pos_weight do treino.
O conjunto de teste não é usado aqui: a avaliação fica em src/evaluate.py.

Uso:
    python -m src.train --modelos mlp cnn1d --sementes 0 1 2
    python -m src.train --subconjunto 0.05 --epocas 2      # teste rápido
"""

import argparse
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from . import data as D
from .models import MODELOS, contar_parametros, criar_modelo

LR = 1e-3
LOTE = 64
EPOCAS = 50
PACIENCIA = 7
SEMENTES = (0, 1, 2)


def escolher_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fixar_sementes(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def auc_macro(y, prob):
    return float(roc_auc_score(y, prob, average="macro"))


@torch.no_grad()
def prever(modelo, X, dispositivo, lote=256):
    """Logits (numpy) para um array X (n, 1000, 12), com o modelo em modo de avaliação."""
    modelo.eval()
    saidas = []
    for i in range(0, len(X), lote):
        xb = torch.from_numpy(X[i:i + lote]).to(dispositivo)
        saidas.append(modelo(xb).cpu())
    return torch.cat(saidas).numpy()


def treinar(nome, semente, conj, pasta, epocas=EPOCAS, paciencia=PACIENCIA, dispositivo=None, verbose=True):
    """Treina um modelo com uma semente. Salva o melhor checkpoint e o histórico por época.

    Devolve um dicionário com o resumo da execução (uma linha do registro de experimentos).
    """
    dispositivo = dispositivo or escolher_dispositivo()
    pasta = Path(pasta)
    (pasta / "checkpoints").mkdir(parents=True, exist_ok=True)
    (pasta / "historicos").mkdir(parents=True, exist_ok=True)
    caminho_ckpt = pasta / "checkpoints" / f"{nome}_s{semente}.pt"

    fixar_sementes(semente)
    modelo = criar_modelo(nome).to(dispositivo)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=LR)
    pos_weight_cpu = torch.from_numpy(conj["pos_weight"])
    perda = nn.BCEWithLogitsLoss(pos_weight=pos_weight_cpu.to(dispositivo))

    X_tr = torch.from_numpy(conj["X_treino"])
    y_tr = torch.from_numpy(conj["y_treino"])
    y_val = torch.from_numpy(conj["y_val"])
    gerador = torch.Generator().manual_seed(semente)

    historico, melhor_auc, melhor_epoca, tempos = [], -np.inf, 0, []
    for epoca in range(1, epocas + 1):
        inicio = time.perf_counter()
        modelo.train()
        ordem = torch.randperm(len(X_tr), generator=gerador)
        soma_perda, logits_tr = 0.0, []
        for i in range(0, len(ordem), LOTE):
            idx = ordem[i:i + LOTE]
            xb, yb = X_tr[idx].to(dispositivo), y_tr[idx].to(dispositivo)
            otimizador.zero_grad()
            logits = modelo(xb)
            valor = perda(logits, yb)
            valor.backward()
            otimizador.step()
            soma_perda += valor.item() * len(idx)
            logits_tr.append(logits.detach().cpu())
        tempo_treino = time.perf_counter() - inicio

        # métricas de treino: acumuladas durante a época (modo de treino, pesos mudando)
        loss_tr = soma_perda / len(X_tr)
        auc_tr = auc_macro(y_tr[ordem].numpy(), torch.cat(logits_tr).numpy())

        logits_val = prever(modelo, conj["X_val"], dispositivo)
        loss_val = nn.functional.binary_cross_entropy_with_logits(
            torch.from_numpy(logits_val), y_val, pos_weight=pos_weight_cpu).item()
        auc_val = auc_macro(conj["y_val"], logits_val)
        tempo_epoca = time.perf_counter() - inicio
        tempos.append(tempo_treino)

        historico.append({
            "epoca": epoca, "loss_treino": loss_tr, "loss_val": loss_val,
            "auc_treino": auc_tr, "auc_val": auc_val,
            "tempo_treino_s": tempo_treino, "tempo_epoca_s": tempo_epoca,
        })
        if not np.isfinite(loss_tr):
            raise RuntimeError(f"{nome} semente {semente}: loss de treino não finita na época {epoca}")

        melhorou = auc_val > melhor_auc
        if melhorou:
            melhor_auc, melhor_epoca = auc_val, epoca
            torch.save({"modelo": nome, "semente": semente, "epoca": epoca, "auc_val": auc_val,
                        "state_dict": modelo.state_dict()}, caminho_ckpt)
        if verbose:
            print(f"[{nome} s{semente}] época {epoca:2d} | loss {loss_tr:.4f}/{loss_val:.4f} | "
                  f"AUC {auc_tr:.4f}/{auc_val:.4f} | {tempo_treino:.1f}s{' *' if melhorou else ''}", flush=True)
        if epoca - melhor_epoca >= paciencia:
            break

    pd.DataFrame(historico).to_csv(pasta / "historicos" / f"{nome}_s{semente}.csv", index=False)
    return {
        "data": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "modelo": nome, "semente": semente,
        "n_parametros": contar_parametros(modelo),
        "epocas_treinadas": len(historico), "melhor_epoca": melhor_epoca,
        "auc_val_melhor": melhor_auc,
        "tempo_medio_treino_epoca_s": float(np.mean(tempos)),
        "tempo_total_s": float(sum(h["tempo_epoca_s"] for h in historico)),
        "dispositivo": str(dispositivo), "n_treino": len(X_tr),
    }


def rodar(modelos, sementes, data_dir="data", pasta="results", subconjunto=None, epocas=EPOCAS, refazer=False):
    """Treina todas as combinações modelo x semente e mantém results/treino_resumo.csv.

    Execuções já registradas no resumo são puladas, o que permite retomar um treino interrompido.
    """
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    caminho_resumo = pasta / "treino_resumo.csv"
    resumo = pd.read_csv(caminho_resumo) if caminho_resumo.exists() else pd.DataFrame()
    dispositivo = escolher_dispositivo()
    print("dispositivo:", dispositivo)

    conj = D.carregar_conjuntos(data_dir, subconjunto=subconjunto, semente=0)
    for nome in modelos:
        for semente in sementes:
            feito = len(resumo) and ((resumo["modelo"] == nome) & (resumo["semente"] == semente)).any()
            if feito and not refazer:
                print(f"[{nome} s{semente}] já está no resumo; pulando")
                continue
            linha = treinar(nome, semente, conj, pasta, epocas=epocas, dispositivo=dispositivo)
            if len(resumo):
                resumo = resumo[~((resumo["modelo"] == nome) & (resumo["semente"] == semente))]
            resumo = pd.concat([resumo, pd.DataFrame([linha])], ignore_index=True)
            resumo.to_csv(caminho_resumo, index=False)
    return resumo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelos", nargs="+", default=list(MODELOS), choices=list(MODELOS))
    p.add_argument("--sementes", nargs="+", type=int, default=list(SEMENTES))
    p.add_argument("--data", default="data")
    p.add_argument("--pasta", default=None, help="pasta de saída (padrão: results, ou results/teste_rapido com --subconjunto)")
    p.add_argument("--subconjunto", type=float, default=None, help="fração do treino para teste rápido (ex.: 0.05)")
    p.add_argument("--epocas", type=int, default=EPOCAS)
    p.add_argument("--refazer", action="store_true", help="treina de novo mesmo que já esteja no resumo")
    a = p.parse_args()
    rapido = a.subconjunto is not None or a.epocas != EPOCAS
    pasta = a.pasta or ("results/teste_rapido" if rapido else "results")
    resumo = rodar(a.modelos, a.sementes, a.data, pasta, a.subconjunto, a.epocas, a.refazer)
    print(resumo.to_string(index=False))


if __name__ == "__main__":
    main()
