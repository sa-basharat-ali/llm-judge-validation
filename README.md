# Validating the judge that decides what you bill for

```
python3 run.py      # stdlib only, no install, ~5 seconds (Monte Carlo, not a single pass)
```

8,000 conversations, 6 intents, one LLM judge, a small human review budget. Generated
data, deterministic seed, no real conversations.

---

## The setup

Under outcome-based pricing the resolution label is not a dashboard metric. It is the
invoice. And nobody can afford to have a human read every conversation, so a model reads
them, and the model becomes a measurement instrument that never gets calibrated against
anything.

```
judge says          81.1%
actually resolved   75.9%
overstated by       +5.2 points, +6.9% relative
```

The judge is not randomly noisy. It over-calls resolution when a conversation **ends
politely**, because a customer who says "ok, thanks anyway" and leaves without their
problem solved reads as a successful close to anything scoring transcript tone. That
pattern is not evenly spread across intents, which is what makes it expensive rather than
merely wrong.

## Four estimators, 400 replications, 250 human labels

| estimator | estimate | RMSE | 95% half-width | coverage |
|---|---|---|---|---|
| **judge only** | 81.1% | 5.20% | **±0.86%** | **0%** |
| human sample only | 74.1% | 3.26% | ±5.42% | 92% |
| corrected | 74.1% | 2.89% | ±4.64% | 90% |
| corrected, stratified | 74.1% | 2.89% | ±4.58% | 88% |

The first row is the whole point. The judge-only estimate has the **tightest interval of
the four** and its 95% interval contains the truth **0% of the time**. Not sometimes.
Never. Precision computed on the wrong quantity is not precision, it is a confident wrong
answer with error bars.

The correction is a difference estimator, the same idea as prediction-powered inference
and about eighty years older than that name:

```
theta_hat = mean_N(judge) + mean_n(human - judge)
Var       = Var_N(judge)/N + Var_n(human - judge)/n
```

Its variance is driven by the variance of the *disagreement* rather than of the outcome,
so a judge that mostly agrees with a human collapses the interval.

## Three things this surfaces that a single accuracy number cannot

### The corrected estimators do not land on the truth either

| | |
|---|---|
| true resolution rate | 75.9% |
| what a reviewer with a 4% error rate measures, in expectation | 73.8% |
| what the corrected estimators return | 74.1% |

They are unbiased *for what the human labels measure*, which is not the truth. Symmetric
reviewer error attenuates any rate toward 50%, so a 4% reviewer error rate pulls a 76%
rate down about 2 points before any estimator sees it.

No amount of statistics recovers that. It needs adjudicated labels, or two reviewers and a
measurement-error model, and either way it is a budget decision rather than a modelling
one. The reason to say it out loud is that the alternative is quietly reporting the
corrected number as the truth, which is the same error as the judge-only row and only
smaller.

### What the correction is worth is a property of your judge, not of the method

| judge rate | judge-human disagreement | human-only CI | corrected CI | ratio |
|---|---|---|---|---|
| 81.1% | 14.2% | ±5.42% | ±4.57% | 0.84 |
| 76.8% | 10.3% | ±5.42% | ±4.01% | 0.74 |
| 74.4% | 8.1% | ±5.42% | ±3.63% | 0.67 |

Note where the curve stops. Reviewer error is 4%, so judge-human disagreement cannot go
below about 8% however good the judge gets. **Your reviewers' own disagreement rate is the
floor on your measurement precision**, and past that point the money goes into label
quality rather than into the judge.

Which is the practical answer to "better judge or more human labels this week".

### When to stop buying labels

| labels | corrected CI | corrected RMSE |
|---|---|---|
| 50 | ±9.60% | 5.41% |
| 250 | ±4.57% | 2.98% |
| 1,000 | ±2.42% | 2.34% |
| 2,000 | ±1.81% | **2.16%** |

Read the interval column and the RMSE column against each other. The interval keeps
shrinking, 9.6% to 1.8% over 40x the labels. RMSE goes 5.4% to 2.2% and then stops,
because it has hit the 2.1-point bias floor from reviewer error.

Past roughly 1,000 labels you are buying tighter intervals around a number that is not
moving closer to the truth. That is where you stop buying labels and start buying label
quality, and nothing but this table tells you where it is.

## Where the damage actually lands

| intent | volume | judge says | actually | overstated |
|---|---|---|---|---|
| billing_dispute | 1,121 | 73.0% | 53.6% | **+19.4%** |
| tech_troubleshoot | 1,221 | 73.7% | 63.5% | +10.2% |
| return_refund | 1,336 | 78.4% | 71.7% | +6.7% |
| cancel_subscription | 947 | 83.5% | 80.0% | +3.5% |
| account_access | 1,449 | 83.4% | 83.7% | -0.3% |
| shipping_status | 1,926 | 89.4% | 91.6% | **-2.3%** |

A 22-point spread. A single global correction fixes the aggregate and leaves every segment
wrong in a different direction.

That matters for one specific reason: a customer whose volume skews toward billing
disputes is over-billed, a customer whose volume skews toward shipping lookups is
under-billed, and the company-wide number looks correct because the errors cancel.
Stratifying the correction is what makes a per-customer resolution rate defensible, and
per-customer is the only grain an invoice has.

It also says where the review budget goes. Sampling proportional to volume spends it on
shipping lookups, where the judge is nearly right. Sampling proportional to volume times
bias variance spends it where the uncertainty is.

## Files

| | |
|---|---|
| `conversations.py` | conversations, ground truth, the biased judge, the imperfect reviewer |
| `estimate.py` | four estimators, Monte Carlo evaluation, the two sweeps |
| `run.py` | the report |

## Where this comes from

I have built the same class of thing on the risk side rather than the agent side: fraud
detection and merchant churn models at Geidea, Saudi Arabia's largest payments processor, across
40,000+ merchants and over a million transactions a day.

The lesson that transferred is that the expensive failure is almost never the model. It is
the measurement layer around the model, which nobody owns, which everybody trusts, and
which is usually reported with error bars computed on the wrong quantity.

Syed Ahmed Basharat Ali. sabasharat.ali@gmail.com | basharat.net
