cd "$(dirname "$0")"/logs/parallel93/"$1"
date; cat status; grep -E 'SYNC_OK|View run|BENCH|Traceback|Error:|Learning iteration|Iteration time:' train.log |tail -10|cut -c1-144; tail -c 320 train.log; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv|head -4
