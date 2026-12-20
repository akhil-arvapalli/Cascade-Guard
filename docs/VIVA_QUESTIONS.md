# Questions the jury may ask

Short answers you can say aloud. Numbers are in [EVAL_REPORT.md](../EVAL_REPORT.md); read
them the evening before. If you do not know something, say so and say how you would find out.

## The idea

**What is it, in one sentence?**
It watches an AI agent that works in several steps, raises an alarm when a made-up fact
enters, and names the step where it entered.

**Why can't you just check the final answer?**
Because the last step can be perfectly faithful to notes that are already wrong. In the
demo, the final answer matches its notes and is still about the wrong company.

**Is this an app or a library?**
Both. It is a server that any agent can send its steps to, a small Python helper to do the
sending, and a web page to watch.

**Who would use it?**
Teams running AI agents where mistakes cost something: medical information, finance, legal
search, customer support.

## How it works

**How do you know a step made something up?**
An entailment model checks whether the texts the step was given prove each sentence it
wrote. If nothing does, we ask the model again and see whether it stands by the statement.

**What is α and how do you measure it?**
How much a step relied on an earlier one. We check how well the earlier statement supports
the new one, and how much support is lost without it. If a document also proves the new
statement, α goes down, because the step did not need to trust the earlier one.

**Why must the α values add up to at most 1?**
A step cannot rely completely on three inputs at once. Attention inside the model works the
same way. Without this rule, risk could grow without limit and Theorem 1 would fail.

**What is the second look?**
When a claim seems unsupported, we ask the model the same question again, ten times. If it
keeps giving the same answer, the first objection was probably unfair. If the answers
differ, the claim was probably made up. Only suspicious steps are asked again.

**Your title page and first report talk about CUSUM and semantic entropy. Where are they?**
We built and measured both. CUSUM is made for long sequences; with the second look in place
it catches as many errors as simply watching the highest risk, so we use the simpler one,
which also needs fewer runs to calibrate. Semantic entropy says how unsure the model is, not
whether this statement is wrong, and it caught less than half as many planted errors. Both
are still in the code and in the results. Dropping an idea because the data says so is part
of the work.

**What does "conformal" give you?**
A promise about false alarms that needs no assumption about the shape of the scores. We
take runs known to be good and put the line so that only the chosen share would cross it.

**How is it real-time?**
Each step is scored when it finishes, before the next one starts. The time per step is in
the report.

## The theory

**What does Theorem 1 say?**
Piled-up risk is at most (depth + 1) times the worst single step. Risk grows at most in a
straight line along a chain.

**How do you prove it?**
Step by step along the chain. With no inputs, cascade score equals own risk. Otherwise each
input has at most d times the worst, the weights add to at most 1, so the step has at most
its own plus d times the worst: d + 1.

**Your earlier draft had a different Theorem 1. Why?**
It divided by the step's own risk. We found a counterexample: own risks 0.9 and 0.1 give a
ratio of 10 where the theorem allowed 2. We corrected the definition, proved the new
version, and kept the counterexample as a test. The old ratio has no limit at all, which is
itself a useful result: checking one step can be wrong by any factor.

**What does NP-hard mean here?**
No fast method is known that always finds the perfect set of steps to check closely. Ours
is guaranteed to reach at least 63% of the best value, and in our tests against trying every
combination it stays above that.

**What does the false-alarm promise not cover?**
It does not say how many bad runs we catch, and it only holds if new runs resemble the ones
used for calibration. After changing the model or the documents, you must calibrate again.

## The experiments

**Where do the test runs come from?**
A real agent with a 3-billion-parameter language model answered questions from MuSiQue, a
public set where each question needs 2 to 4 facts and the right answer to every step is
known.

**Why plant errors instead of using real ones?**
To know for certain where the mistake is. We swap one right answer for a wrong one of the
same type and let the agent carry on. We also report the agent's own mistakes, separately.

**Doesn't planting errors make it too easy?**
Yes, in one way. We plant errors in runs the model got right, so when asked again it tends
to give the right answer, which exposes the planted one. Its own mistakes it may repeat.
That is why both are reported, and the results on natural errors are clearly lower. The wrong answers
are chosen by a fixed rule, not by a model, so they do not favour any method.

**Did you tune on the test data?**
No. We designed the method on 660 development questions, which also set the alarm line. Then
we froze it, generated 360 new questions, and measured once.

**What did you compare with?**
Checks of the final answer, checks of each step alone, repeated sampling (SelfCheckGPT
style), CHARM, and versions of our own method with parts removed.

**Why such a small language model?**
It had to run on a laptop with a 4 GB graphics card, and anyone can repeat the experiment.
The method only sees the text of the steps, so it works with any model.

## Comparison and limits

**Isn't there already a paper like this?**
CHARM (June 2026) studies the same problem. It mixes three signals with fixed weights and
does not report how often the starting step is found; it lists guaranteed false alarms as
future work. CURA (August 2026) has guaranteed false alarms, but watches computer-use logs
and names no step. VeriTrail, from Microsoft Research, does name a stage (next question). We
bring these together while the agent is running.

**Did you compare with them?**
With CHARM, yes, on the same runs and with the same rule for false alarms. CascadeGuard caught 93%
of planted errors, CHARM 61% in the best of twelve versions we tried for it. On naming the step of
the agent's own errors CHARM was slightly better, 35% against 30%, too close to call. We adapted
CHARM to our agent ourselves and corrected a wrong label in its published code, and we say so.
Its paper reports better numbers with another agent and other errors; ours do not contradict them.
CURA is for computer-use agents and VeriTrail for finished runs, so we did not run those.

**VeriTrail also draws a graph and finds where the error came in. What is different?**
VeriTrail (ICLR 2026) starts when the work is finished. It takes each claim of the final
answer and lets a language model follow it backward until the support is gone. We check every
step as it finishes, so the alarm can come before the next step uses a wrong statement. We
also limit false alarms with a proof, and we measured how often we name the right step: 98% for
planted errors, only 30% for the agent's own. VeriTrail's people checked final answers, so its
paper does not say how often the named stage is right. In its favour: it shows the trail for correct claims too,
and it was tested on far larger graphs than ours.

**When does it fail?**
When the document itself is wrong: the step is then faithful to a false source. When the
model makes the same mistake again when asked twice. And when the mistake is in a calculation
or a tool call: on AgentHallu, 693 logs of other agents with much maths and tool use, it did no
better than guessing. We report that, because it shows what the method is for: steps that state
facts from documents.

**What would you do next?**
Test with larger models and longer runs, add a check for calculations and tool calls, and
test for documents that contradict each other.
