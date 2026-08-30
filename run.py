#!/usr/bin/env python3
"""python3 run.py   (stdlib only, ~5s: it is Monte Carlo, not a single pass)"""
import os, sys, json, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import conversations, estimate

line = lambda c="=", n=84: print(c * n)
rows = conversations.build()
N = len(rows)
truth = st.mean(r["_true_resolved"] for r in rows)
judge = st.mean(r["judge_resolved"] for r in rows)
human_estimand = truth * (1 - conversations.HUMAN_ERROR) + (1 - truth) * conversations.HUMAN_ERROR

print()
line()
print("  VALIDATING THE JUDGE THAT DECIDES WHAT YOU BILL FOR")
line()
print(f"  {N:,} conversations, {len(conversations.INTENTS)} intents, one LLM judge, "
      f"a small human review budget")

print("\n\n1. THE MEASUREMENT INSTRUMENT NOBODY MEASURES\n")
print("   Under outcome-based pricing the resolution label is not a dashboard metric.")
print("   It is the invoice. And nobody can afford to have a human read every")
print("   conversation, so a model reads them, and the model becomes a measurement")
print("   instrument that never gets calibrated against anything.\n")
print(f"   judge says          {judge:.1%}")
print(f"   actually resolved   {truth:.1%}")
print(f"   overstated by       {judge - truth:+.1%} absolute, {(judge-truth)/truth:+.1%} relative")
print("\n   The judge is not randomly noisy. It over-calls resolution when a conversation")
print("   ENDS POLITELY, because a customer who says 'ok, thanks anyway' and leaves")
print("   without their problem solved reads as a successful close to anything scoring")
print("   transcript tone. That pattern is not evenly spread across intents, which is")
print("   what makes it expensive rather than merely wrong.")

# ---- 2. estimators ----------------------------------------------------------
print("\n\n2. FOUR WAYS TO ESTIMATE THE TRUE RATE, 400 REPLICATIONS, 250 HUMAN LABELS\n")
_, res = estimate.monte_carlo(rows, n_label=250, reps=400)
print(f"   {'estimator':<24}{'estimate':>10}{'RMSE':>9}{'95% half-width':>17}{'coverage':>11}")
print("   " + "-" * 73)
for r in res:
    mark = "  <--" if r["estimator"] == "judge only" else ""
    print(f"   {r['estimator']:<24}{r['mean']:>10.1%}{r['rmse']:>9.2%}"
          f"{r['half_width']:>16.2%}{r['coverage']:>11.0%}{mark}")

jo = next(r for r in res if r["estimator"] == "judge only")
ho = next(r for r in res if r["estimator"] == "human sample only")
cs = next(r for r in res if r["estimator"] == "corrected, stratified")
print(f"\n   The first row is the whole point. The judge-only estimate has the tightest")
print(f"   interval of the four, plus or minus {jo['half_width']:.2%}, and its 95% interval contains the")
print(f"   truth {jo['coverage']:.0%} of the time. Not sometimes. Never. Precision computed on the")
print(f"   wrong quantity is not precision, it is a confident wrong answer with error bars.")
print(f"\n   That is what a resolution-rate dashboard reports today, at every company")
print(f"   scoring its own agents with a model, and the interval it draws is real")
print(f"   sampling error around a number that is not the one anybody wants.")

# ---- 3. the human floor -----------------------------------------------------
print("\n\n3. WHY THE CORRECTED ESTIMATORS DO NOT LAND ON THE TRUTH EITHER\n")
print(f"   true resolution rate                        {truth:.1%}")
print(f"   what a human reviewer with a {conversations.HUMAN_ERROR:.0%} error rate")
print(f"   measures, in expectation                    {human_estimand:.1%}")
print(f"   what the corrected estimators return        {cs['mean']:.1%}")
print(f"\n   They are unbiased. They are unbiased for WHAT THE HUMAN LABELS MEASURE, which")
print(f"   is not the truth. Symmetric reviewer error attenuates any rate toward 50%, so")
print(f"   a {conversations.HUMAN_ERROR:.0%} reviewer error rate pulls a {truth:.0%} rate down about "
      f"{(truth-human_estimand)*100:.1f} points before")
print(f"   any estimator sees it.")
print(f"\n   No amount of statistics recovers that. It needs adjudicated labels, or two")
print(f"   reviewers and a measurement-error model, and either way it is a budget")
print(f"   decision rather than a modelling one. The reason to say it out loud is that")
print(f"   the alternative is quietly reporting the corrected number as the truth, which")
print(f"   is the same error as the judge-only row and only smaller.")

# ---- 4. what the correction is worth ----------------------------------------
print("\n\n4. WHAT THE CORRECTION IS WORTH DEPENDS ENTIRELY ON THE JUDGE\n")
sweep = estimate.judge_quality_sweep()
print(f"   {'judge rate':>12}{'disagreement':>15}{'human-only CI':>16}{'corrected CI':>15}{'ratio':>9}")
print("   " + "-" * 70)
for s in sweep:
    print(f"   {s['judge_rate']:>12.1%}{s['disagreement']:>15.1%}"
          f"{s['human_half']:>15.2%}{s['corrected_half']:>15.2%}{s['ratio']:>9.2f}")
print(f"\n   The difference estimator's variance is driven by the variance of the")
print(f"   DISAGREEMENT, not of the outcome. So the precision it buys is a property of")
print(f"   the judge, not of the method. At today's judge, disagreeing {sweep[0]['disagreement']:.0%} of the time,")
print(f"   the correction shrinks the interval to {sweep[0]['ratio']:.0%} of human-only. Get the judge to")
print(f"   {sweep[-1]['disagreement']:.0%} disagreement and it goes to {sweep[-1]['ratio']:.0%}.")
print(f"\n   Note where the curve stops. Reviewer error is {conversations.HUMAN_ERROR:.0%}, so judge-human")
print(f"   disagreement cannot go below about {2*conversations.HUMAN_ERROR:.0%} however good the judge gets. Your")
print(f"   reviewers' own disagreement rate is the floor on your measurement precision,")
print(f"   and past that point the money goes into label quality rather than into the judge.")
print(f"\n   Which is the practical answer to 'better judge or more human labels this week'.")

# ---- 5. label budget --------------------------------------------------------
print("\n\n5. HOW MANY HUMAN LABELS DO YOU ACTUALLY NEED\n")
curve = estimate.label_budget_curve(rows)
print(f"   {'labels':>8}{'human-only CI':>17}{'corrected CI':>16}{'human RMSE':>14}{'corrected RMSE':>17}")
print("   " + "-" * 73)
for c in curve:
    print(f"   {c['n']:>8,}{c['human_half']:>16.2%}{c['corrected_half']:>16.2%}"
          f"{c['human_rmse']:>14.2%}{c['corrected_rmse']:>17.2%}")
ratio = st.mean(c["corrected_half"] / c["human_half"] for c in curve)
print(f"\n   Interval width scales as one over the square root of the label count, so a")
print(f"   width ratio of {ratio:.2f} is worth about {1/ratio**2 - 1:.0%} more human labels, for free, at")
print(f"   every budget. That is the honest size of the win at this judge quality: real,")
print(f"   and not a different order of magnitude. It grows exactly as fast as the judge does.")
print(f"\n   Now read the two RMSE columns down instead of the two interval columns.")
first, last = curve[0], curve[-1]
print(f"   The interval keeps shrinking, {first['corrected_half']:.1%} to {last['corrected_half']:.1%}, "
      f"a {1-last['corrected_half']/first['corrected_half']:.0%} reduction over")
print(f"   {last['n']//first['n']}x the labels. RMSE goes {first['corrected_rmse']:.1%} to "
      f"{last['corrected_rmse']:.1%} and then stops, because it has hit the")
print(f"   {truth - human_estimand:.1%} bias floor from reviewer error and cannot go below it.")
print(f"\n   Past roughly {[c['n'] for c in curve if c['corrected_rmse'] < 1.15 * last['corrected_rmse']][0]:,} "
      f"labels you are buying tighter intervals around a number that")
print(f"   is not moving any closer to the truth. That is the point to stop buying labels")
print(f"   and start buying label quality, and nothing but this table tells you where it is.")

# ---- 6. segment bias --------------------------------------------------------
print("\n\n6. WHERE THE DAMAGE ACTUALLY LANDS\n")
seg = estimate.segment_bias(rows)
print(f"   {'intent':<24}{'volume':>9}{'judge says':>13}{'actually':>11}{'overstated':>13}")
print("   " + "-" * 72)
for s in seg:
    print(f"   {s['intent']:<24}{s['n']:>9,}{s['judge']:>13.1%}{s['true']:>11.1%}"
          f"{s['bias']:>+13.1%}")
spread = seg[0]["bias"] - seg[-1]["bias"]
print(f"\n   The bias ranges from {seg[-1]['bias']:+.1%} to {seg[0]['bias']:+.1%}, a "
      f"{spread:.0%} spread. A single global correction")
print(f"   fixes the aggregate and leaves every segment wrong in a different direction.")
print(f"\n   That matters for one specific reason: a customer whose volume skews toward")
print(f"   {seg[0]['intent']} is over-billed, and a customer whose volume skews toward")
print(f"   {seg[-1]['intent']} is under-billed, while the company-wide number looks")
print(f"   correct because the errors cancel. Stratifying the correction is what makes a")
print(f"   per-customer resolution rate defensible, and per-customer is the only grain")
print(f"   an invoice has.")
print(f"\n   It also says where the review budget goes. Sampling proportional to volume")
print(f"   spends it on {seg[-1]['intent']}, where the judge is nearly right.")
print(f"   Sampling proportional to volume times bias variance spends it where the")
print(f"   uncertainty is.")

json.dump({"true_rate": truth, "judge_rate": judge, "human_estimand": human_estimand,
           "estimators": res, "judge_sweep": sweep, "label_curve": curve,
           "segment_bias": seg}, open("results.json", "w"), indent=2, default=float)
print("\n   -> results.json\n")
line()
