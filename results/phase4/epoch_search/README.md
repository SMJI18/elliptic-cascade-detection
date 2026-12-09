# Extended epoch search

Run phase4_epoch_search.py with each classifier name, evolvegcn and roland, then run its report action. Set ELLIPTIC_ZIP to the original real archive. Run paper/epoch_table.py to generate the manuscript values. Earlier fit records under dynamic and weber preserve the shorter searches.

For each of five fitting seeds we search widths 16 and 32. We fit through step 29 and monitor pooled AP on steps 30 to 34. Every candidate gets 100 epochs. If its highest validation AP falls within the last 12 epochs, the candidate gets 25 more epochs. The rule repeats until at least 12 later observations follow its best epoch. We choose the first maximum on ties. A validation F1 maximizing threshold comes from the chosen checkpoint. Neither selection nor stopping reads test predictions.

For the main protocol we restore the weights at the selected epoch. For the Weber split we restart with the same seed, refit the scaler through step 34 and train the selected width for the selected epoch count using steps 1 to 34. We apply the earlier validation threshold unchanged. The saved predictions cover steps 35 to 49 and include unlabeled transactions. The report verifies the step, ID and label of every exported transaction against the matched reference population. It also checks that both candidate widths for every seed reached an interior validation peak.

The validation criterion identifies the best observed checkpoint under this finite search. It cannot establish convergence of all model parameters or exclude a higher peak with a longer search.
