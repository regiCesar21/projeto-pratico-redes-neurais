# Redes neurais na classificação de ECG (PTB-XL)

Projeto da disciplina de Redes Neurais (2026). Compara cinco arquiteturas (MLP, CNN 1D, LSTM, GRU e ResNet 1D) na classificação multirrótulo de ECGs de 12 derivações da base [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) em cinco superclasses diagnósticas (NORM, MI, STTC, CD, HYP), e usa Grad-CAM 1D para ver em que trechos do sinal as redes convolucionais se apoiam.

Todos os modelos seguem o mesmo protocolo: divisão por paciente (folds 1–8 treino, 9 validação, 10 teste), Adam, parada antecipada pela AUC-ROC macro na validação e três sementes por modelo.

## Resultado principal

AUC-ROC macro no teste (média ± desvio de 3 sementes):

| MLP | CNN 1D | LSTM | GRU | ResNet 1D |
| :-: | :-: | :-: | :-: | :-: |
| 0,6863 ± 0,0066 | 0,9250 ± 0,0005 | 0,9239 ± 0,0017 | 0,9228 ± 0,0004 | **0,9278 ± 0,0015** |

Métricas por classe, intervalos de confiança, curvas de treino e figuras do Grad-CAM estão em `results/`.

## Como rodar

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

1. Baixe o PTB-XL 1.0.3 e extraia o zip em `data/`.
2. Treine os modelos: `.venv/bin/python -m src.train` (use `--subconjunto 0.05 --epocas 2` para um teste rápido).
3. Execute os notebooks em ordem: `01_dados`, `02_modelos_treino`, `03_avaliacao`, `04_gradcam`.

## Estrutura

```
src/         dados, modelos, treino, avaliação e Grad-CAM
notebooks/   as quatro etapas, em ordem
results/     métricas (CSV), figuras, históricos de treino e predições
data/        base PTB-XL (não versionada)
```

## Referências

- Wagner, P. et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7:154.
- Strodthoff, N. et al. (2021). Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE Journal of Biomedical and Health Informatics*, 25(5):1519–1528.
