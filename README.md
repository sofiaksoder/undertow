# Undertow

[![tests](https://github.com/sofiaksoder/UNDERTOW/actions/workflows/ci.yml/badge.svg)](https://github.com/sofiaksoder/UNDERTOW/actions/workflows/ci.yml)

Undertow estimates hidden market volatility from daily returns using a particle filter, written from scratch in NumPy.

**[Live demo](https://sofiaksoder.github.io/UNDERTOW/)**

[![Undertow live demo](docs/figures/demo_sea_state.jpg)](https://sofiaksoder.github.io/UNDERTOW/)

## Results

SPY, fitted on 2010-2018 and tested on 2019-2024. Lower is better.

| method | QLIKE | MAE vs 5-day realized vol |
|---|---:|---:|
| GARCH(1,1) | **-8.242** | **0.347%** |
| Particle filter (fitted) | -8.230 | 0.349% |
| EWMA (0.94) | -8.192 | 0.399% |
| 20-day rolling std | -8.141 | 0.396% |

Diebold-Mariano tests on QLIKE show the filter beats the rolling standard deviation (p = 0.003). Its differences from EWMA (p = 0.064) and GARCH (p = 0.095) are not significant at the 5% level.

## Model

    h_t = mu + phi * (h_{t-1} - mu) + sigma_eta * eta_t
    r_t = exp(h_t / 2) * eps_t,        eta_t, eps_t ~ N(0, 1)

`h_t` is the hidden log-variance and `r_t` the daily return. Jump and Student-t variants are optional.

## Run it

Requires Python 3.10+.

    pip install -r requirements.txt && pip install -e .
    pytest

To run the demo locally, start `python3 -m http.server` and open `http://localhost:8000/web/index.html`.

## Limitations

- No leverage effect: return and volatility shocks are independent.
- Parameters are estimated once, with no uncertainty on them.
- Results cover one asset, and true volatility is only observed through noisy proxies.

## License

[MIT](LICENSE)
