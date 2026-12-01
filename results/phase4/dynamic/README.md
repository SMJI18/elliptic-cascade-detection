# Frozen dynamic graph baselines

The EvolveGCN-H implementation follows the authors' top-k matrix summary and matrix GRU update. It evolves each convolution weight before applying it to that snapshot. The weights stay in the autograd graph for the entire input sequence. [IBM source](https://github.com/IBM/EvolveGCN/blob/master/egcn_h.py)

The ROLAND implementation follows the GRU update at each graph layer, using the learned reset and update gates on the concatenation of current and previous representations. Previous states are joined by transaction ID. This release has no transaction ID shared between snapshots, so the prior state is always zero for an incoming transaction. [Stanford source](https://github.com/snap-stanford/roland/blob/master/graphgym/models/layer.py)

Both adaptations use two layers, directed GCN normalization with self loops, a linear node head and a three-snapshot causal input window. Older inputs supply features and edges only. All nodes participate in graph computations. Only known outcomes contribute to the loss. The review experiment uses the existing two-width neural tuning protocol on the same chronological blocks. The selection files record each configuration's validation AP and best epoch.

Set ELLIPTIC_ZIP to the original data archive and run these commands from the root.

```sh
python phase4_dynamic.py evolvegcn
python phase4_dynamic.py roland
python phase4_dynamic.py report
python -m unittest test_phase4_dynamic
```

Each compressed file contains the full test population for one fitted seed. The report command rebuilds per-seed and per-step metrics from those files.
