"""Os cinco modelos do projeto. Todos recebem x no formato (lote, 1000, 12) e devolvem 5 logits.

Cada modelo reorganiza a entrada como precisa: a MLP achata, as convolucionais
transpõem para (lote, 12, 1000) e as recorrentes usam a sequência como está.
CNN1D e ResNet1D expõem `ultima_conv` (última camada Conv1d). O Grad-CAM 1D usa a saída do
último bloco convolucional, já depois de BatchNorm e ReLU: ver `src/gradcam.py`.
"""

import torch
import torch.nn as nn

N_DERIVACOES = 12
N_AMOSTRAS = 1000
N_CLASSES = 5


class MLP(nn.Module):
    """Baseline sem noção de vizinhança: sinal achatado (12.000) -> 512 -> 256 -> 5."""

    def __init__(self, ocultas=(512, 256), dropout=0.3):
        super().__init__()
        camadas, entrada = [], N_DERIVACOES * N_AMOSTRAS
        for h in ocultas:
            camadas += [nn.Linear(entrada, h), nn.ReLU(), nn.Dropout(dropout)]
            entrada = h
        camadas.append(nn.Linear(entrada, N_CLASSES))
        self.rede = nn.Sequential(*camadas)

    def forward(self, x):
        return self.rede(x.flatten(1))


class CNN1D(nn.Module):
    """Quatro blocos conv(k=7) + BatchNorm + ReLU + MaxPool(2), média global e camada linear."""

    def __init__(self, canais=(32, 64, 128, 256), kernel=7, dropout=0.3):
        super().__init__()
        blocos, entrada = [], N_DERIVACOES
        for i, c in enumerate(canais):
            blocos += [nn.Conv1d(entrada, c, kernel, padding=kernel // 2, bias=False), nn.BatchNorm1d(c), nn.ReLU()]
            if i < len(canais) - 1:  # sem pooling depois do último bloco: mais resolução para o Grad-CAM
                blocos.append(nn.MaxPool1d(2))
            entrada = c
        self.extrator = nn.Sequential(*blocos)
        self.ultima_conv = [m for m in self.extrator if isinstance(m, nn.Conv1d)][-1]
        self.classificador = nn.Sequential(nn.Dropout(dropout), nn.Linear(entrada, N_CLASSES))

    def forward(self, x):
        h = self.extrator(x.transpose(1, 2))
        return self.classificador(h.mean(dim=2))


class _Recorrente(nn.Module):
    """Rede recorrente bidirecional de 2 camadas; a saída de todos os passos é resumida
    por média e máximo no tempo antes da camada linear."""

    celula = None

    def __init__(self, oculta=128, camadas=2, dropout=0.3):
        super().__init__()
        self.rnn = self.celula(
            N_DERIVACOES, oculta, num_layers=camadas, batch_first=True, bidirectional=True,
            dropout=dropout if camadas > 1 else 0.0,
        )
        self.classificador = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * oculta, N_CLASSES))

    def forward(self, x):
        saida, _ = self.rnn(x)  # (lote, 1000, 2 * oculta)
        resumo = torch.cat([saida.mean(dim=1), saida.amax(dim=1)], dim=1)
        return self.classificador(resumo)


class LSTM(_Recorrente):
    celula = nn.LSTM


class GRU(_Recorrente):
    celula = nn.GRU


class BlocoResidual(nn.Module):
    """conv(k=5) + BN + ReLU + conv(k=3) + BN, somado ao atalho (conv 1x1 se a forma mudar)."""

    def __init__(self, entrada, saida, stride):
        super().__init__()
        self.conv1 = nn.Conv1d(entrada, saida, 5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(saida)
        self.conv2 = nn.Conv1d(saida, saida, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(saida)
        self.relu = nn.ReLU()
        self.atalho = None
        if stride != 1 or entrada != saida:
            self.atalho = nn.Sequential(nn.Conv1d(entrada, saida, 1, stride=stride, bias=False), nn.BatchNorm1d(saida))

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.relu(h + (x if self.atalho is None else self.atalho(x)))


class ResNet1D(nn.Module):
    """ResNet 1D pequena: conv inicial (k=7) e três estágios de dois blocos residuais."""

    def __init__(self, canais=(64, 128, 256), blocos_por_estagio=2, dropout=0.3):
        super().__init__()
        self.inicio = nn.Sequential(
            nn.Conv1d(N_DERIVACOES, canais[0], 7, padding=3, bias=False), nn.BatchNorm1d(canais[0]), nn.ReLU()
        )
        blocos, entrada = [], canais[0]
        for i, c in enumerate(canais):
            for j in range(blocos_por_estagio):
                blocos.append(BlocoResidual(entrada, c, stride=2 if (j == 0 and i > 0) else 1))
                entrada = c
        self.blocos = nn.Sequential(*blocos)
        self.ultima_conv = self.blocos[-1].conv2
        self.classificador = nn.Sequential(nn.Dropout(dropout), nn.Linear(entrada, N_CLASSES))

    def forward(self, x):
        h = self.blocos(self.inicio(x.transpose(1, 2)))
        return self.classificador(h.mean(dim=2))


MODELOS = {"mlp": MLP, "cnn1d": CNN1D, "lstm": LSTM, "gru": GRU, "resnet1d": ResNet1D}


def criar_modelo(nome):
    return MODELOS[nome]()


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
