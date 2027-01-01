#!/bin/bash
# Print the Stage 5b runs for the chosen configuration, in the plan's order, as input for submit.sh:
#   bash scripts/exp1_sata/plan_5b.sh D | bash scripts/exp1_sata/submit.sh
# main 10% -> random 10% -> main 100% -> no-adapter 10%, then the main runs at 1% and 25% labels, which were
# added to the plan on request. Runs that exist already are skipped by submit.sh;
# config A on burn scars is left out because the Exp 1B checkpoints are reused.
set -eu
C="$1"
runs() {  # <name> <budget> <label>
  for ds in burn sacrop; do
    if [ "$ds $1" = "burn sata_A" ]; then continue; fi
    for seed in 42 123 456; do echo "${ds}_$1 $2 $seed $3"; done
  done
}
runs "sata_$C" 010 "24L + SATA-Merge $C"
runs "random_$C" 010 "Random control $C"
runs "sata_$C" 100 "24L + SATA-Merge $C"
runs "noadapter_$C" 010 "SATA-Merge $C without adapter"
runs "sata_$C" 001 "24L + SATA-Merge $C"
runs "sata_$C" 025 "24L + SATA-Merge $C"
