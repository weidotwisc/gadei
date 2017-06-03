## grep training loss
grep "loss" lid-0.stdout | grep "TRAIN" | cut -d':' -f4 | cut -d$'\t' -f1
## grep test accuracy
grep "accuracy" lid-0.stdout | grep "TESTING SUMMARY" | cut -d':' -f5 | cut -d' ' -f3
