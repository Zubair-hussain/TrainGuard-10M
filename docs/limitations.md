---
title: Limitations and responsible use
description: What TrainGuard-10M cannot show, including the gap between simulated and real ML training telemetry, and how to use it responsibly.
---
# Limitations and responsible use

## The main limit

**Everything is simulated.** The model learned rules written in `generate.py`. High scores may mean only that those rules are easy to recover.

## Known gaps

| Gap | Effect |
|---|---|
| Failures always build up over 25 steps | Real failures can be sudden, or take hours |
| Only two failure types | No network faults, data errors, disk problems or preemption |
| Noise is Gaussian and independent | Real telemetry has bursts, drift and correlated noise |
| Fixed 100-step runs | Real runs vary widely in length |
| One simulated device | No multi-GPU or multi-node behaviour |
| Runs continue after an event | Real runs usually stop |
| One training seed | Score variation is unknown |
| Simple baselines only | The need for a GRU is not proven |

## Before real use

1. Collect real telemetry with permission, and define failure labels carefully.
2. Split by run, and also by time or cluster.
3. Compare with strong baselines.
4. Measure precision, recall and false alarms per day at your chosen threshold.
5. Check calibration, and keep a person in the loop.
