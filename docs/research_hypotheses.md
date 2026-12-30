# Hypotheses and decision rules

All hypotheses are untested. H9 and H10 were added on 2026-12-28, before any model was trained. "Growth" is net log
XRP growth at base costs in paired outer folds. "Interval" is a 95% block-bootstrap interval of the
paired difference.

| ID | Hypothesis | Comparison | Supported if |
|---|---|---|---|
| H1 | Relative momentum predicts relative returns | Momentum-only linear model against a constant forecast | Squared error falls and the interval excludes 0 |
| H2 | Order flow adds value | All inputs with and without the order flow and volume group | Growth interval excludes 0 |
| H3 | Derivatives data add value | All inputs with and without the group, on folds where it is learned | Growth interval excludes 0 |
| H4 | The relationship depends on regime | Skill by regime, regimes defined from past data only | Interval for the difference excludes 0 |
| H5 | The neural network beats or complements other models | TCN against the best other model, and their average | Growth interval excludes 0 for either comparison |
| H6 | Tuning the decision rule helps | Tuned against default hurdle settings | Interval excludes 0 and choices are stable across folds |
| H7 | Added complexity does not pay after costs | LightGBM and TCN against the linear model | Upper end of the interval is below 0.02 log growth per fold |
| H8 | On-chain valuation adds value | All inputs with and without the three on-chain columns | Growth interval excludes 0 |
| H9 | Market regime inputs add value | All inputs with and without the regime group | Growth interval excludes 0 |
| H10 | Portfolio state adds value | All inputs with and without the state group | Growth interval excludes 0 |

- Each verdict is supported, not supported or inconclusive. An interval containing 0 is not proof of no
  effect.
- Phase 08 gives provisional verdicts on development data. Phase 09 adds evidence for the frozen
  candidate only; it does not retest every hypothesis.
- H7 needs a margin because it claims a small or absent benefit. The 0.02 is a judgement: a gain below
  about 2% per fold would not justify the extra complexity.
- H3 can use only the later folds, so its evidence is weaker.
- The price, risk and relation groups are also removed one at a time, as a description without a verdict.
- The ten tests are corrected together (see `statistical_testing.md`).
