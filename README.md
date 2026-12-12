# RNN-Based Sequential Data Prediction System

A pure frontend (**HTML / CSS / Vanilla JavaScript**) interactive web app for exploring how **Recurrent Neural Networks (RNNs)** work on time-series and sequential data—no backend, database, or external libraries required.

## Screenshots

![RNN Hero Dashboard](images/hero-dashboard.png)

![RNN Live Training & Forecast](images/training-forecast.png)

## What's included

The page walks through the complete sequential modeling flow in 10 interactive sections:

1. **Overview & Objectives:** High-level signal flow from input window `[x_{t-k} ... x_t]` through the RNN hidden state `h_t` to the forecast `ŷ_{t+1}`.
2. **About RNN & Unrolled Visualizer:** Explains `h_t = tanh(W_hh * h_{t-1} + W_xh * x_t + b_h)` with a step-by-step unrolled RNN stepper (`Prev`, `Next`, `Auto Play`).
3. **Multi-Domain Datasets:** Switch between Daily Energy Demand, Atmospheric Temperature, Financial Market Index, Synthetic Sinusoidal Wave, or paste your own custom comma-separated series, with live summary stats and rolling-average plots.
4. **Preprocessing Pipeline:** Interactive sliders for sliding window size (`k` from `3` to `7`) and chronological train/test split (`60%` to `90%`), plus raw vs. Min-Max `[0, 1]` previews.
5. **Architecture Inspector:** Toggle hidden units (`16`, `32`, `64`) and inspect layer shapes and BPTT details.
6. **Live Training Simulation:** Adjust target epochs (`20`–`100`) and learning rate, then watch Training vs. Validation Loss, Prediction vs. Actual, MAE/MSE/RMSE/$R^2$, and the epoch log update live.
7. **Sequence Prediction:** Enter custom sequences or load presets (`Upward Trend`, `Oscillating Wave`, `Sudden Dip`, `Latest Dataset Window`) to forecast `+1`, `+3`, or `+5` steps ahead and inspect hidden-state magnitudes.
8. **Visualization Dashboard:** Test comparison, residual error spread, error histogram, and hidden-state activation charts.
9. **Workflow Explorer & Industry Applications:** Click through each pipeline stage and compare Vanilla RNN vs. LSTM vs. GRU vs. Transformer.

## Running locally

```bash
git clone https://github.com/aleezaumer46/RNN-Sequential-Prediction-System.git
cd RNN-Sequential-Prediction-System
python -m http.server 8000
```

Then open `http://localhost:8000` in your browser (or open `index.html` directly).
