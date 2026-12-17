cd "$(dirname "$0")"/logs/proprio10_1217
date
for f in *k/train.log; do echo "$f"; grep -E 'View run at|Starting training loop|Error:|Traceback' "$f"|tail -3; grep -E 'Learning iteration|Iteration time:|Policy/grad_norm' "$f"|tail -3; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
