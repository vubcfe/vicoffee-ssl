# Copy to env.sh, adjust, then `source env.sh`.
export VICOFFEE_DATA=$PWD/data            # ViCoffee-S2 v3 data/ folder (s2_10m_2023_2025.h5, labels_10m.h5, splits.json, ...)
export VICOFFEE_CODE=$PWD/data/../code    # ViCoffee-S2 release code/ folder (used only by rf_sites.py)
export PRESTO_DIR=$PWD/external/presto    # Galileo is expected next to it: external/galileo
export TESSERA_DIR=$PWD/data/tessera      # written by tessera_fetch.py
export VICOFFEE_RUNS=$PWD/runs            # where runs, models and caches are written (analysis scripts take it as argv[1])
