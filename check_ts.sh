cd "$(dirname "$0")"/logs/ts93/$1
date; cat status; grep -E 'View run at|TS |Traceback|Error:|SYNC_OK|Learning iteration|Iteration time:|group released' train.log|tail -14|cut -c1-176; tail -c 190 train.log; if test -e eval.log;then tail -c 210 eval.log;fi; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv|head -4
