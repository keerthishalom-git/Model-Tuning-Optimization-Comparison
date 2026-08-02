# Model Tuning & Optimization Comparison (Course 2 Project)

Extends the Project 1 digit classifier by systematically comparing **6 variants** of the
same model — different optimizers, learning rates, and with/without batch normalization —
to see real evidence of what actually helps, instead of just taking it on faith.

## What this actually tests

| Experiment | What it's testing |
|---|---|
| SGD (plain) | The baseline optimizer — simplest form of gradient descent |
| SGD + Momentum | Does momentum (remembering past gradients) speed up training? |
| Adam (lr=0.001, default) | The "usually just works" default learning rate |
| Adam (lr=0.01, too high) | What happens when the learning rate is too aggressive |
| Adam (lr=0.0001, too low) | What happens when it's too conservative |
| Adam + BatchNorm | Does batch normalization improve on the best optimizer setup? |

## 1. Set up (reuses the same pattern as Project 1)

```bash
python -m venv venv
venv\Scripts\activate          # Windows — Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## 2. Run it

```bash
python train_comparison.py
```

This trains **6 separate models** (8 epochs each), so it'll take roughly 4-6x longer than
Project 1 — expect somewhere around 10-20 minutes total on a normal laptop CPU. You'll see
each experiment's training progress print one after another.

## 3. What you'll get

- Console output: a summary table comparing test accuracy, test loss, and training time
  across all 6 experiments, plus which one performed best
- `comparison_accuracy.png` — all 6 experiments' validation accuracy curves on one chart
- `comparison_loss.png` — same, but for loss
- `results_summary.json` — the raw numbers, saved so you have them later

## What to actually say about this project

Once you've run it and have your real numbers:

> "Systematically compared 6 model configurations (SGD, SGD+Momentum, Adam at 3 learning
> rates, and Adam with batch normalization) on the same architecture, achieving my best
> result of [YOUR ACTUAL BEST %] test accuracy with [YOUR ACTUAL BEST CONFIG]. Demonstrated
> that [YOUR ACTUAL FINDING, e.g. 'too-high learning rates destabilize training while
> too-low ones converge too slowly']."

**Be ready to explain, using YOUR actual chart:**
- Which optimizer converged fastest (look at how quickly each curve rises in
  `comparison_accuracy.png`) — Adam usually beats plain SGD here, but check your real chart
- What happened with the "too high" learning rate — did it train unstably, or plateau early?
  This is a genuinely good thing to look at closely, since a real bad learning rate often
  produces a visibly jagged or erratic curve compared to a smooth one
- Whether batch normalization actually helped in your results, or made little difference —
  and if it made little difference, that's a real, honest finding worth being able to say
  out loud rather than assuming it always helps

**The most important interview skill this project builds:** the ability to look at a chart
and say something specific and true about it, rather than a generic "training went well."
Actually open your `comparison_accuracy.png` and find one real, concrete thing to point at
before you talk about this project anywhere.
