# Weber split check

The five seeds use the existing validation-selected hidden widths. For each width we fit on steps 1 to 29, select the epoch by pooled AP on steps 30 to 34 and select a threshold by illicit F1 on that same validation block. We reinitialize and fit through step 34 for that many epochs, fit the scaler on that prefix, then score steps 35 to 49. The threshold stays fixed during refitting. Metrics include the validation threshold and the fixed half-probability threshold. The longer diagnostics use the training and validation blocks only. They never select test predictions.

## Reference comparison

The EvolveGCN-H implementation uses the authors' normalized projection, top-k summary, matrix reset and update gates, and newly evolved weight in each graph convolution. It keeps gradients through the history window. Our main model uses a linear node classifier on the final embedding. The post hoc skip experiment uses the reference option that feeds the current local features to the readout. It holds the width and epoch of each seed fixed. [IBM reference implementation](https://github.com/IBM/EvolveGCN/blob/master/egcn_h.py)

The ROLAND implementation uses graph convolution followed by the authors' GRU form within each layer. The reset gate acts on the previous embedding before the candidate update. The state lookup matches transaction identifiers. Our experiment uses a short causal history and node classification. The dataset has no returning transaction identifiers, so this task cannot measure the value of persistent node memory. [Stanford reference implementation](https://github.com/snap-stanford/roland/blob/master/graphgym/models/layer.py)

Weber and colleagues report illicit F1 for EvolveGCN in Table 2. They also describe weighted loss for their graph experiments. Our headline metric is AP. The dates match, while features, loss, architecture settings, training budget and threshold selection can affect the comparison. The extracted published F1 appears in published.csv. [Weber et al.](https://arxiv.org/pdf/1908.02591)

Run phase4_weber.py for each model, first in ordinary mode and again with the diagnostic option. Then run phase4_weber_skip.py and paper/weber_check.py. The final script verifies each saved score file against the test identities and recomputes AP and the reported F1 values before writing the manuscript paragraph.
