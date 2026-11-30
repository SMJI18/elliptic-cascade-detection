# Phase 3 experiment record

The supplied originals are archived in original/. The research and graph control adapters import the upstream feature and donor functions directly. Tree estimators come from repeated_benchmark.py. Review budgets use review_policy.py. The feedback replay extends the memory windows and label availability rules of feedback_delay.py to three model families. All prediction runs use protocol.load(), which verifies the three real data digests. Each scores all transactions. AP uses known labels only.

## Tuning and controls

Phase 2 selected one neural width by validation checkpoint and gave forest, boosting and logistic two hyperparameter candidates each. For Phase 3 each neural variant compares widths 16 and 32, with up to ten epochs each and patience three. The two validation AP candidates per tree model use the original estimators. Forest compares leaf sizes 2 and 1. Boosting compares maximum leaf counts 31 and 15. Logistic is the unchanged Phase 2 reference. Parity refers to configuration count, not training cost or the number of checkpoint inspections. Training ends at 29 and validation uses 30 to 34. Five matched fit seeds are evaluated on 35 to 49. This historical test period had been inspected during earlier development.

The ablations vary excitation, lagged network activity, integration, and solver-state attention. The recurrent replacement uses a GRU. The stochastic variant uses Euler-Maruyama with learned state-dependent diffusion, averaging eight reproducible paths at evaluation. The deterministic Euler control separates noise from the solver change. The macro placebo permutes training contexts and draws evaluation donors from the training period only. It does not measure the value of historical geopolitical information.

Both graph controls retain each transaction's own features. The forest receives a permuted donor's original two-hop summary. The neural control moves incoming edge lists between recipients. Each runs with unrestricted within-step shuffling and with an additional indegree match. The no-graph neural variant removes GAT messages but retains snapshot pooling. These interventions test predictive dependence and change neighborhood distributions.

## Retraining and hybrid

The feedback experiments start deployment with labels through step 34 available. They compare a frozen fit, expanding history and the last eight available snapshots under hypothetical one-step and four-step label delays. Every prediction has an earlier training cutoff. Expanding neural updates take one incremental pass over newly available labels. Recent-window neural retraining starts from scratch using the Phase 2 selected epochs and width 16. Compare adaptation with its own frozen control. Actual label availability and the selection process for known labels are unobserved.

The primary hybrid uses temporal out-of-fold neural scores. Its forest head trains on steps 10 to 29 with matched local-only controls, selects on 30 to 34 and scores 35 to 49. Its neural encoders train only on preceding prefixes. The separate embedding experiment fits the head on 30 to 34. Treat it only as a diagnostic with its own matched head.

## Rebuild

Activate the Phase 2 environment and set ELLIPTIC_ZIP as in README.md. Run phase3_baselines.py and phase3_neural.py with Python, then phase3_controls.py once per positional family (forest and neural). Run phase3_adapt.py with its family option for neural, trees, stack and hybrid. Finally run phase3_report.py. No retraining is needed to rebuild tables from the saved predictions.

Tables contain matched seed differences and pointwise percentile intervals under nonwrapping three-snapshot blocks sampled separately on each side of step 43. Pooled AP ranks transactions across snapshots. Mean snapshot AP weights each snapshot equally. Bootstrap intervals condition on the fitted seeds, use only observed labels and share the same resampled periods across models. The intervals are exploratory and unadjusted for multiple comparisons.
