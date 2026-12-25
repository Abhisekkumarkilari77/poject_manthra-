# Final model comparison

Set-aside flow groups, mean of six seeds. All models saw the same training flows.

## Clean detection, macro-F1

| Model | CIC → CIC | UNSW → UNSW | CIC → UNSW | UNSW → CIC |
| --- | --- | --- | --- | --- |
| LightGBM | 0.989 | 0.910 | 0.492 | 0.416 |
| XGBoost | 0.989 | 0.912 | 0.492 | 0.397 |
| Logistic regression | 0.948 | 0.764 | 0.490 | 0.593 |
| Monotone LightGBM (diagnostic) | 0.968 | 0.883 | 0.492 | 0.470 |
| Network, plain, 12 epochs | 0.958 | 0.850 | 0.478 | 0.653 |
| Network, plain, 30 epochs | 0.970 | 0.879 | 0.550 | 0.563 |
| Network, joint loss, 12 epochs | 0.948 | 0.822 | 0.484 | 0.660 |
| Network, joint loss, 30 epochs | 0.965 | 0.863 | 0.611 | 0.538 |
| Network, adversarial (selected for G9) | 0.960 | 0.856 | 0.602 | 0.558 |
| Network, class loss x4, 30 epochs (selected for G11) | 0.969 | 0.873 | 0.629 | 0.524 |
| Fixed weights 1/1/1/0.2 | 0.948 | 0.822 | 0.484 | 0.660 |
| Class loss x4 | 0.955 | 0.839 | 0.489 | 0.626 |
| Generalization loss x4 | 0.947 | 0.817 | 0.481 | 0.655 |
| Adaptive (uncertainty) weights | 0.955 | 0.845 | 0.519 | 0.616 |
| Gradient-norm balancing | 0.946 | 0.820 | 0.484 | 0.659 |
| Without generalization loss | 0.949 | 0.827 | 0.484 | 0.675 |
| Without robustness loss | 0.958 | 0.844 | 0.478 | 0.648 |
| Without explanation loss | 0.949 | 0.828 | 0.495 | 0.662 |

Rows from "Fixed weights" down are the loss-weight study for G11. "Fixed weights" repeats the joint-loss recipe with the new code and gives the same results, which confirms that the new code reproduces the old network.

## Attacks still caught after the strongest attack

Changes of up to 5 times, 200 queries, the lower of the score-guided and decision-only attack, 300 attack flows per run.

| Attacks still caught | CIC → CIC | UNSW → UNSW | CIC → UNSW | UNSW → CIC | Grid attack, CIC → CIC | Grid attack, UNSW → UNSW |
| --- | --- | --- | --- | --- | --- | --- |
| Network, adversarial (selected for G9) | 88.4% | 80.6% | 6.9% | 68.6% | 88.6% | 79.7% |
| LightGBM | 71.0% | 14.0% | 0.0% | 0.5% | 70.9% | 13.3% |
| Monotone LightGBM (diagnostic) | 94.1% | 85.6% | 0.3% | 23.0% | 94.1% | 85.6% |
| Network, plain, 12 epochs | 8.3% | 12.2% | 0.1% | 51.1% | 7.4% | 10.6% |
| Network, plain, 30 epochs | 9.3% | 7.0% | 0.0% | 27.5% | not run | not run |
| Network, joint loss, 12 epochs | 78.0% | 25.7% | 0.8% | 29.3% | 77.3% | 22.4% |
| Network, joint loss, 30 epochs | 80.3% | 44.7% | 2.6% | 13.7% | 80.4% | 44.5% |
| Network, class loss x4, 30 epochs (selected for G11) | 78.0% | 39.2% | 1.3% | 17.8% | 77.0% | 37.4% |

The grid attack is exploratory. It tries 1,000 combinations per flow and was written after the final test.

## Cost

| Model | Training, seconds | Prediction, microseconds per flow | SHAP, milliseconds per flow |
| --- | --- | --- | --- |
| LightGBM | 3.7 | 29.9 | 10.7 |
| XGBoost | 4.4 | 16.1 |  |
| Logistic regression | 0.6 | 0.5 |  |
| Monotone LightGBM (diagnostic) | 3.0 | 48.9 |  |
| Network, plain, 12 epochs | 10.9 | 10.0 |  |
| Network, plain, 30 epochs | 10.2 | 7.8 |  |
| Network, joint loss, 12 epochs | 21.3 | 8.6 | 3.3 |
| Network, joint loss, 30 epochs | 46.3 | 7.8 |  |
| Network, adversarial (selected for G9) | 63.1 | 7.7 |  |
| Network, class loss x4, 30 epochs (selected for G11) | 48.8 | 7.8 |  |
| Fixed weights 1/1/1/0.2 | 21.1 | 7.9 |  |
| Class loss x4 | 21.4 | 7.8 |  |
| Generalization loss x4 | 21.9 | 7.5 |  |
| Adaptive (uncertainty) weights | 22.9 | 7.8 |  |
| Gradient-norm balancing | 26.1 | 8.0 |  |
| Without generalization loss | 21.9 | 8.2 |  |
| Without robustness loss | 21.8 | 8.1 |  |
| Without explanation loss | 10.1 | 7.9 |  |

Measured on 8 CPU cores with six runs at the same time and one thread each. Use the values to compare models, not as absolute speed.

## Conclusion

- **Clean traffic, same network:** LightGBM and XGBoost are best.
- **Traffic changed by an attacker, same network:** the adversarial network raises recall from 25.7% to 80.6% on UNSW. Monotone LightGBM is as good or better and simpler.
- **A new network:** no model is good enough to use.

The locked models in `results/xids/models` could not be scored on the set-aside flows, because their training flows may include some of them. The same recipes were trained again instead (`net_base`, `net_full`, `lightgbm`).
