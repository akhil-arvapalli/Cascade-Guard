# What is left

## Before submitting the paper
- [ ] Choose the conference; check its page limit, template and anonymity rules
- [ ] Confirm all authors, their order and e-mail addresses (`paper/conference.tex`)
- [ ] Every author reads the paper and can explain Theorem 1 and Proposition 2
- [ ] Similarity check with the college's tool
- [ ] Read the venue's rules on AI assistance and disclose it where they ask for it; every author
  goes through the text and puts it in their own words where it does not sound like them
- [x] College report and slides rebuilt with the measured results (kept outside this repository)
- [x] Push the code (branch `v1-real-models`)
- [ ] Merge that branch into `main`: the college report and the slides link to this repository

## Good next experiments
- [x] Compare with CHARM, the closest related method (`eval/charm.py`, section in `EVAL_REPORT.md`)
- [ ] Optional courtesy: tell CHARM's author about the wrong label in the public code
- [ ] A second, larger language model
- [ ] Runs with ten or more steps, where CUSUM should pay off
- [ ] Read 50 natural failures by hand: some "wrong" steps only differ from the reference

## Product
- [ ] A check for calculations and tool calls, which entailment cannot judge
- [ ] Detect documents that contradict each other
- [ ] Load earlier runs from Postgres into the dashboard
- [ ] Login page for the dashboard
