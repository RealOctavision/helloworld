#!/bin/zsh
# Reordered GPU queue (11/29 01:00): after the running pw817 finishes, time-split windows first, then pr817 last.
D=${0:A:h}
while pgrep -f "runner.py all53" >/dev/null; do sleep 30; done
echo "pw817 finished (queue2 start)"
sed -i '' 's/^while pgrep -f run_more.sh.*$/: # wait handled by run_queue2.sh/' $D/run_windows.sh
WINS="${WINS:-w0 w9 w6 w3}" $D/run_windows.sh
SPECS="pr817:1:817:sub_train_random.npy" $D/run_more.sh
echo QUEUE2_DONE
