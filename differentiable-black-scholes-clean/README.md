# Differentiable Black-Scholes

Neural network option pricing in PyTorch, with the Greeks recovered by automatic differentiation.

A small feed-forward network is trained to reproduce the Black-Scholes call-pricing function. Because the network is differentiable end to end, the option sensitivities — Delta, Gamma, Vega — are obtained directly from the trained model by differentiating the price with respect to its inputs, using the same autograd engine that computes parameter gradients during training. The closed-form Black-Scholes Greeks are used only as a benchmark to check accuracy.

## Why this is interesting

Black-Scholes already has analytical prices and Greeks, so no network is needed to price a vanilla call. The point is the method, not the instrument.

For payoffs where no closed form exists — American and many exotic options, or models such as local-stochastic and rough volatility — Greeks are normally computed by bumping inputs and re-pricing (finite differences) or by Monte Carlo. Both are slow, and both are noisy for higher-order sensitivities like Gamma. If a network learns the pricing map once, every Greek becomes a single backward pass: fast, exact for the learned function, and available up to second order. This is the idea behind learning-network pricing (Hutchinson, Lo and Poggio, 1994) and the differentiable machinery underneath deep hedging (Bühler et al., 2019) and deep learning of volatility surfaces (Horvath et al., 2021).

This project demonstrates the approach in the one setting where the answer is known exactly, so the method can be validated against ground truth before being applied where it isn't.

## Method

**Parameterisation.** Fixing the strike at K = 1 without loss of generality, the network maps four dimensionless inputs to the scaled price:

```
[ moneyness S/K , time to expiry T , rate r , volatility σ ]  →  C / K
```

This drops one input dimension and makes the learned surface scale-free, which is standard in this literature. Training data is generated from the closed-form pricer over wide ranges (moneyness 0.6–1.4, maturities 0.05–2y, vol 5–60%, rates 0–8%), so there is no external dataset and the project reproduces on any machine.

**Architecture.** A four-hidden-layer MLP (128 units) with **Softplus** activations. The activation choice is deliberate and is the most important modelling decision in the project. Gamma is a *second* derivative of price with respect to spot; ReLU is piecewise linear, so its second derivative is zero almost everywhere and its autograd Gamma would collapse to zero. Softplus is smooth, so the network produces a continuous Gamma surface.

**Training.** Adam, MSE on the scaled price, batch size 1,024, 100 epochs with a cosine learning-rate schedule. Train and validation loss are tracked every epoch.

**Greeks.** After training, the sensitivities are read off with `torch.autograd.grad`:

```
Delta = ∂C/∂S   = ∂c/∂m       (first order, w.r.t. moneyness)
Vega  = ∂C/∂σ   = ∂c/∂σ       (first order, w.r.t. vol)
Gamma = ∂²C/∂S² = ∂²c/∂m²     (second order, w.r.t. moneyness)
```

Gamma differentiates through the first gradient, so the first backward pass is built with `create_graph=True`.

## Results

Trained on 212,500 samples and evaluated on a separate, seed-controlled 50,000-sample test set (about five minutes on a laptop CPU):

| metric | value |
| --- | --- |
| Price RMSE (scaled price C/K) | 4.4 × 10⁻³ |
| Price MAE | 3.0 × 10⁻³ |
| Price max absolute error | 3.3 × 10⁻² |
| Price R² | 0.9992 |
| Delta MAE | 1.1 × 10⁻² |
| Vega MAE | 2.6 × 10⁻² |
| Gamma MAE | 2.1 × 10⁻¹ |

The first-order Greeks match the analytical curves closely. Gamma carries more error and some roughness near the boundaries — an expected consequence of differentiating a learned function twice (Gamma peaks near 2.8 at the money, so the error is roughly 7–8% of the peak).

**Price fit and out-of-sample error distribution**

![Price accuracy](results/price_accuracy.png)

**Greeks: PyTorch autograd vs closed form**

![Greeks](results/greeks.png)

**Training and validation loss**

![Training loss](results/training_loss.png)

## Repository layout

```
differentiable-black-scholes/
├── main.py                 end-to-end: data → train → evaluate → figures
├── src/
│   ├── black_scholes.py    closed-form price and Greeks (benchmark)
│   ├── data.py             synthetic data generation (no external files)
│   ├── model.py            the PricingNet (smooth-activation MLP)
│   ├── train.py            training loop with validation and LR schedule
│   ├── greeks.py           autograd Delta / Gamma / Vega
│   └── evaluate.py         metrics and figures
├── results/                figures, metrics.json, trained weights
├── notebooks/
│   └── demo.ipynb          short narrative walkthrough
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt
python main.py
```

This regenerates everything in `results/`. The run is seeded, so the numbers above reproduce. Common options:

```bash
python main.py --epochs 100 --n-samples 250000 --seed 42
```

## Limitations and extensions

- The target is European calls under Black-Scholes, which has a closed form; the contribution is methodological. The natural next step is the case where no closed form exists — American options, or a stochastic/local volatility model priced by Monte Carlo — using the trained network for fast Greeks.
- Second-order Greeks (Gamma) are the accuracy bottleneck and the place where smooth activations, denser sampling near the money, and longer training matter most.
- No-arbitrage shape constraints (monotonicity in moneyness, convexity in strike) are not enforced; a shape-constrained architecture would guarantee them by construction.
- Calibration to real market implied-volatility surfaces is out of scope here but a clear direction.

## References

- Hutchinson, Lo and Poggio (1994). A Nonparametric Approach to Pricing and Hedging Derivative Securities via Learning Networks. *Journal of Finance*.
- Bühler, Gonon, Teichmann and Wood (2019). Deep Hedging. *Quantitative Finance*.
- Horvath, Muguruza and Tomas (2021). Deep Learning Volatility. *Quantitative Finance*.

---

*Independent quantitative finance project, built alongside the MSc Finance & Economics at LSE.*
