"""Support conversations, ground truth resolution, and an LLM judge with realistic bias.

The setup that makes this matter: outcome-based pricing. When a company bills per
resolved conversation, the resolution label is not a dashboard metric, it is the invoice.
Nobody can afford to have a human read every conversation, so an automated judge reads
them, and the judge becomes a measurement instrument that nobody validates.

The judge here is not randomly noisy. It is biased in the specific way LLM judges are
biased in practice: it over-calls resolution when a conversation ENDS POLITELY. A
customer who says "ok, thanks anyway" and leaves without their problem solved reads as a
successful close to a model scoring transcript tone, and that pattern is not uniformly
distributed across intents. Billing disputes end politely and unresolved far more often
than shipping lookups do.

That non-uniformity is the whole problem. A uniform bias is a constant you subtract once.
A bias that varies by segment means every per-customer number is wrong by a different
amount, and the aggregate can look fine while no individual invoice is right.

Deterministic seed. No real conversations.
"""
import random

SEED = 60421

# intent: (share of volume, true resolution rate, P(ends politely | unresolved))
INTENTS = {
    "shipping_status":     (0.24, 0.91, 0.22),
    "account_access":      (0.18, 0.84, 0.28),
    "return_refund":       (0.17, 0.72, 0.46),
    "tech_troubleshoot":   (0.15, 0.63, 0.51),
    "billing_dispute":     (0.14, 0.55, 0.68),   # ends politely and unresolved, constantly
    "cancel_subscription": (0.12, 0.79, 0.35),
}

JUDGE_TP        = 0.96   # P(judge says resolved | truly resolved). Judges rarely miss a win
JUDGE_FP_POLITE = 0.62   # P(judge says resolved | unresolved AND ended politely)
JUDGE_FP_BLUNT  = 0.07   # P(judge says resolved | unresolved AND ended badly)
HUMAN_ERROR     = 0.04   # human reviewers are not oracles either


def build(n=8000, seed=SEED):
    rnd = random.Random(seed)
    intents = list(INTENTS)
    weights = [INTENTS[i][0] for i in intents]
    rows = []
    for i in range(n):
        intent = rnd.choices(intents, weights=weights)[0]
        _, res_rate, polite_rate = INTENTS[intent]
        resolved = rnd.random() < res_rate
        polite = True if resolved else rnd.random() < polite_rate
        judge = (rnd.random() < JUDGE_TP) if resolved else \
                (rnd.random() < (JUDGE_FP_POLITE if polite else JUDGE_FP_BLUNT))
        rows.append({
            "conversation_id": f"C{i:06d}", "intent": intent,
            "turns": max(2, int(rnd.gauss(6 if resolved else 9, 3))),
            "ended_politely": int(polite), "judge_resolved": int(judge),
            "_true_resolved": int(resolved),          # ground truth, never used directly
        })
    return rows


def human_label(row, rnd):
    """A human reviewer's label. Expensive, near-truth, not truth.

    Modelling human error rather than assuming it away matters, because the correction is
    only unbiased with respect to whatever the human labels measure. If the reviewers are
    themselves biased the method inherits that bias, and saying so out loud is the
    difference between a statistical method and a claim."""
    t = row["_true_resolved"]
    return 1 - t if rnd.random() < HUMAN_ERROR else t


if __name__ == "__main__":
    rows = build()
    n = len(rows)
    tr = sum(r["_true_resolved"] for r in rows) / n
    jr = sum(r["judge_resolved"] for r in rows) / n
    print(f"{n:,} conversations")
    print(f"  true resolution rate  {tr:.1%}")
    print(f"  judge resolution rate {jr:.1%}   (+{jr-tr:.1%} absolute, {(jr-tr)/tr:+.1%} relative)")
