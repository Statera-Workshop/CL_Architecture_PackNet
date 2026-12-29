# CL_Architecture_PackNet

**PAI-SG Phase 11 `PackNet` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| PackNet | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) | from_scratch, S budget | pass | 0.975 | 5 / 5 |

## Method

Prune, retrain and freeze a share of the weights for every task. Reference with the same seed, network and epochs: plain sequential fine-tuning; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Mallya & Lazebnik, PackNet: Adding multiple tasks to a single network by iterative pruning, CVPR 2018

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, task identity known (task-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_packnet` | 0.975 | 0.903 | 0.913 | 0.622 -> 0.009 | pass |
| 778 | `cl_packnet_s778` | 0.974 | 0.895 | 0.905 | 0.621 -> 0.016 | pass |
| 779 | `cl_packnet_s779` | 0.973 | 0.886 | 0.896 | 0.650 -> 0.004 | pass |
| 780 | `cl_packnet_s780` | 0.976 | 0.836 | 0.846 | 0.627 -> 0.004 | pass |
| 781 | `cl_packnet_s781` | 0.973 | 0.805 | 0.815 | 0.669 -> 0.004 | pass |

All 5 finished seeds: mean 0.974, range 0.973 - 0.976 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| til | [0.9883, 0.9765, 0.941, 0.987, 0.9732, 0.9837] |
| cil | [0.9833, 0.9347, 0.9323, 0.9432, 0.8161, 0.9561] |
| forgetting | 0.0 |
| ref_forgetting | 0.0895 |
| scenario | TIL |
| ref_sequential | 0.9029 |
| epochs | 15 |
| train_min | 0.5 |
| peak_vram_gb | 0.68 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model packnet --name cl_packnet
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
