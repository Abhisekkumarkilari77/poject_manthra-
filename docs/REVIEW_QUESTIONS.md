# Review questions and answers

Short answers you can say aloud. Every number is from the project's own results.

## The project

**1. What does your project do?**
It reads records of network traffic and decides if each flow is normal or an attack. It also explains the decision, and it refuses automatic use when it cannot keep the allowed error limits.

**2. What is new in it?**
SHAP, ADWIN and LightGBM already exist. Our new part is testing transfer, attacks, drift, explanations and refusal together, on the same models and data, with rules fixed before the final tests.

**3. Which datasets did you use?**
The two main ones are CIC-IDS2017 (2,114,796 flows after cleaning) and UNSW-NB15 (1,653,775). 5G-NIDD, IoT-23, ToN-IoT and HIKARI-2021 were used for outside tests.

**4. Which inputs does the model use?**
13 inputs that both datasets can supply, made from duration, packets, bytes and protocol. IP addresses are not used as inputs.

**5. How good is the detection?**
On the same network, the best model (Random Forest) has a macro-F1 of 0.989 on CIC and 0.909 on UNSW. On a new network without labels it is much weaker.

**6. Why macro-F1 and not accuracy?**
Most flows are normal, so a model that always says "normal" would have high accuracy. Macro-F1 counts both classes equally.

## The research gaps

**7. How many gaps did you fill?**
Nine of 11 have a result we can claim: four as first defined (G3, G4, G7, G9), four with a narrower claim (G2, G5, G6, G11) and one weak pass (G10). G1 and G8 are open.

**8. What does "narrower claim" mean?**
The first claim failed, but a smaller one passed. For example, G11 works with 500 labelled flows of the new network. These claims were chosen after earlier results, so they are weaker evidence, and we say so.

**9. Why is G10 only a weak pass?**
Retraining after an alarm met its mark on IoT-23, but never retraining met it too. On ToN-IoT it missed.

**10. Why is G1 not filled?**
All 12 runs had to catch at least 80% of attacks with at most 5% false alarms. With 500 labels, 11 of 12 passed; one had 5.11% false alarms. We did not change the limit after seeing that.

**11. What happened in your last G1 test?**
Labels arrived in time order, up to 2,000 per run. Over 98% of attacks were caught in every run, but false alarms were too high, so only 1 of 12 runs passed.

**12. Why is G8 not filled?**
We looked for a smaller set of features that works on every network. One follow-up method beat all 13 features in 12 of 12 runs, but it caught only 9.4% of attacks from CIC to UNSW, so it is not usable. It was not confirmed on any new network, and in the five-network test the chosen features made results worse on every one.

**13. Why did you use 500 labels?**
Someone has to label these flows by hand, so the number must stay small to be practical. We also tried 0, 100, 1,000, 2,000 and up to 40,000 in different studies.

**14. Would more labels solve G1?**
Not with our 13 inputs on every network. With up to 40,000 labels, HIKARI-2021 reached only 49.5% of attacks caught and 5G-NIDD 70.0%.

## Trust in the results

**15. How did you avoid data leakage?**
Identical flows always stay in the same part, so none is in both training and test data. We also report results without near copies.

**16. How do we know you did not change the rules later?**
For the final tests, limits, models and thresholds were locked with file hashes before the test labels were opened. Failed tests are reported too.

**17. How strong is it against an attacker?**
After strong changes to the flows, joint training raises the attacks still caught from 11.7% to 79.3% on CIC, and from 13.9% to 26.1% on UNSW. This was tested on flow records, not on a live network.

**18. Do SHAP explanations show when the model is wrong?**
No. In our tests SHAP strength was not a good error flag. Entropy, a measure of the model's uncertainty, worked better.

**19. Can it be used in a real company today?**
No. It is a research prototype. False alarms on a new network are still too high.

**20. What is future work?**
G1 and G8 on a network never used before, with inputs that mean the same thing everywhere. One dataset, InSDN, is reserved and unopened for that test.
