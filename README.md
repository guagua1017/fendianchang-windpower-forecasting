# Wind power forecasting with sliding-window VMD and five regressors

Research code for the paper *"Sliding-Window Variational Mode Decomposition for Very
Short-Term Wind Power Forecasting: A Controlled Five-Model Study"*.

A single wind farm (Biliuhe collector line, 2019-01-01 to 2019-05-21, 15-min resolution)
is used to compare five regressors — LSTM, GRU, TCN, a Transformer-encoder baseline
(named `Informer` in the code, see the caveat below) and XGBoost — under four feature
sets, two VMD mode counts (`K`) and one shared training protocol.

| Headline (validation set) | RMSE (MW) | MAE (MW) | R² |
|---|---|---|---|
| **TCN + 8D_FULL_WS2** (best RMSE) | **4.693** | 3.101 | **0.8723** |
| TCN + 4D_CORE (best MAE) | 4.694 | **3.001** | 0.8723 |
| GRU + 4D_CORE | 4.723 | 3.064 | 0.8707 |
| LSTM + 7D_FULL | 4.775 | 3.131 | 0.8679 |
| Informer (Transformer encoder) + 8D_FULL_WS2 | 4.775 | 3.035 | 0.8678 |
| XGBoost + 7D_FULL | 4.852 | 3.208 | 0.8635 |

The full protocol, all 16 configurations and the paper (CVPR 2026 author-kit LaTeX) are
in [`paper/`](paper/).

## Repository layout

```
fendianchang/
├── raw_data/                 # original wind-power + weather Excel reports (13,493 rows each)
├── data_pipeline/            # loading, cleaning, sliding-window dataset construction
├── feature_engineering/      # sliding-window VMD (each window decomposed independently)
├── models/                   # LSTM / GRU / TCN / Transformer-encoder ("Informer") definitions + weights
├── train_eval/               # shared weighted-MSE trainer + RMSE/MAE/R^2
├── config.py, config_model.py# paths, sequence lengths, Bayesian-tuned hyper-parameters
├── train_*_6feat.py          # one entry point per model
├── model_loader.py           # inference-time loading, VMD, scaling
├── streamlit_app.py          # demo web UI (login, prediction, analysis, logs, backups)
├── results/                  # per-run metrics (json) and prediction curves (png)
├── scalers/                  # legacy scaler pickle files (kept for reference; inference reads models/)
└── paper/                    # CVPR 2026 template LaTeX source, figures and compiled PDF
```

## Model caveats (read before citing the names)

- **TCN** follows Bai et al. (2018): causal dilated convolutions (`Chomp1d` trimming),
  residual blocks, dilation `2**i` for three stacked blocks (`num_channels=[63,126,126]`,
  `kernel_size=2`, `dropout=0.19`). The strict causal receptive field is
  `1 + 2*(k-1)*(1+2+4) = 15` steps (3.75 h). Weight normalisation from the original paper
  is not used; gradients are clipped instead (shared trainer).
- **Informer** is an *encoder-only* Transformer baseline: linear input projection,
  sinusoidal positional encoding, `nn.TransformerEncoder` (d_model 46, 1 head, 1 layer),
  last-step pooled linear head to 4 outputs. ProbSparse attention, self-attention
  distilling, the generative decoder and value/temporal embeddings are **not**
  implemented — the module name is kept for consistency with `config_model.py`.
- **GRU** uses a single recurrent layer, so `nn.GRU(dropout=...)` has no effect on it.
  **XGBoost** is trained per flattened target step (multi-output via `y.reshape(-1)`).

## Clean split rules

- Features are standardised with `MinMaxScaler` fitted on the training split only;
  one feature scaler and one target scaler per model, saved under `models/`.
- Samples are split chronologically 80/20 (no shuffling).
- VMD is fitted per sample window; the validation/test windows are never decomposed as
  one long signal.
- Reported numbers are **validation-split** metrics (the split used for early stopping).
  No held-out test split or cross-validation is stored in this repository.

## Reproduce

```bash
pip install -r requirements.txt
python train_tcn_6feat.py       # or train_gru_6feat.py, train_lstm_6feat.py, train_xgb_6feat.py
streamlit run streamlit_app.py  # interactive demo
```

Trained weights are provided (`models/*.pth`, `models/*.json`, `models/*_scaler.pkl`).
To try the demo UI, build a CSV or Excel with the columns `日期`, `时间`, `风速(m/s)`,
`风向(°)`, `空气密度(kg/m³)`, `实际功率(MW)`, `温度(℃)`, `湿度(RH)`, `气压(KPa)` from the
last ≥96 rows of the merged dataset (see `data_pipeline/data_processor.py`).

## Paper

`paper/main.pdf` (CVPR 2026 template, rebuilt without the placeholder Paper ID; the
official style files `cvpr.sty`, `ieeenat_fullname.bst` and the paper source are in
`paper/`). Build with `cd paper && tectonic main.tex`.
