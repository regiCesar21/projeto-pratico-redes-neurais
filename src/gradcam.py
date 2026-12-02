"""Grad-CAM 1D para a CNN 1D e a ResNet 1D (Parte 4).

O alvo são os mapas de ativação do último bloco convolucional, depois do BatchNorm
e da ReLU (125 pontos no tempo na CNN 1D, 250 na ResNet 1D). O mapa é temporal:
vale para as 12 derivações ao mesmo tempo, porque as convoluções misturam os canais.

Como os dois modelos terminam em média global + camada linear, o Grad-CAM aqui
coincide com o CAM clássico (os pesos de cada canal são os da camada linear / L).
"""

import numpy as np
import torch
import torch.nn.functional as F

from .models import CNN1D, ResNet1D

# janelas aproximadas em relação ao pico R (ms); fixas, não ajustadas à frequência cardíaca
JANELAS_MS = {"onda P": (-240, -100), "QRS": (-50, 50), "segmento ST": (60, 160), "onda T": (160, 360)}
FS = 100  # Hz


def camada_alvo(modelo):
    """Módulo cuja saída são os mapas de ativação do último bloco convolucional."""
    if isinstance(modelo, CNN1D):
        return modelo.extrator
    if isinstance(modelo, ResNet1D):
        return modelo.blocos
    raise TypeError("Grad-CAM implementado só para CNN1D e ResNet1D")


def grad_cam(modelo, X, classes, dispositivo="cpu", lote=128, normalizar=True):
    """Mapas Grad-CAM para um conjunto de exames.

    X: array (n, 1000, 12) padronizado. classes: índice da classe alvo (int ou array de n).
    Devolve array (n, 1000): ReLU da soma ponderada dos mapas, interpolada para as 1000
    amostras e, se normalizar=True, dividida pelo máximo de cada exame (valores em [0, 1]).
    """
    modelo.eval()
    classes = np.broadcast_to(np.asarray(classes), (len(X),))
    guardado = {}
    gancho = camada_alvo(modelo).register_forward_hook(lambda m, e, saida: guardado.update(A=saida))
    cams = []
    try:
        for i in range(0, len(X), lote):
            xb = torch.from_numpy(X[i:i + lote]).to(dispositivo)
            cb = torch.from_numpy(classes[i:i + lote].copy()).to(dispositivo)
            logits = modelo(xb)
            A = guardado["A"]  # (lote, canais, L)
            grad = torch.autograd.grad(logits.gather(1, cb[:, None]).sum(), A)[0]
            pesos = grad.mean(dim=2, keepdim=True)  # importância de cada canal
            cam = F.relu((pesos * A).sum(dim=1, keepdim=True))  # (lote, 1, L)
            cam = F.interpolate(cam, size=X.shape[1], mode="linear", align_corners=False)[:, 0]
            if normalizar:
                cam = cam / cam.amax(dim=1, keepdim=True).clamp_min(1e-12)
            cams.append(cam.detach().cpu().numpy())
    finally:
        gancho.remove()
    return np.concatenate(cams)


def detectar_picos_r(sinal_mv, fs=FS):
    """Índices dos picos R numa derivação (sinal bruto em mV), no estilo Pan-Tompkins simplificado:
    derivada ao quadrado, média móvel de 120 ms e picos separados por pelo menos 300 ms.
    Cada detecção é ajustada para o extremo local do sinal (±80 ms)."""
    from scipy.signal import find_peaks

    energia = np.diff(sinal_mv.astype(np.float64), prepend=sinal_mv[0]) ** 2
    largura = max(int(0.12 * fs), 1)
    energia = np.convolve(energia, np.ones(largura) / largura, mode="same")
    limiar = 0.3 * np.percentile(energia, 98)
    if limiar <= 0:
        return np.array([], dtype=int)
    picos, _ = find_peaks(energia, height=limiar, distance=int(0.3 * fs))
    centrado = sinal_mv - np.median(sinal_mv)
    raio = int(0.08 * fs)
    ajustados = []
    for p in picos:
        a, b = max(p - raio, 0), min(p + raio + 1, len(sinal_mv))
        ajustados.append(a + int(np.argmax(np.abs(centrado[a:b]))))
    return np.unique(ajustados)


def media_por_batimento(serie, picos, antes_ms=300, depois_ms=500, fs=FS):
    """Média de 'serie' (1000,) em janelas alinhadas aos picos R. Devolve (n_pontos,) ou None."""
    antes, depois = int(antes_ms * fs / 1000), int(depois_ms * fs / 1000)
    trechos = [serie[p - antes:p + depois + 1] for p in picos if p - antes >= 0 and p + depois < len(serie)]
    return np.mean(trechos, axis=0) if trechos else None


def concentracao_por_janela(cam, picos, fs=FS):
    """Para cada janela de JANELAS_MS: média do CAM na janela / média do CAM no exame.

    1 significa atenção igual à média do exame; acima de 1, atenção concentrada na janela.
    """
    base = cam.mean()
    if base <= 0 or len(picos) == 0:
        return None
    saida = {}
    for nome, (a_ms, b_ms) in JANELAS_MS.items():
        valores = []
        for p in picos:
            a, b = p + int(a_ms * fs / 1000), p + int(b_ms * fs / 1000)
            if a >= 0 and b < len(cam):
                valores.append(cam[a:b + 1].mean())
        saida[nome] = float(np.mean(valores) / base) if valores else np.nan
    return saida
