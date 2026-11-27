#!/usr/bin/env bash
# Global models used as baselines, pinned to the commits used for the reported runs.
set -e
mkdir -p external && cd external
git clone https://github.com/nasaharvest/presto.git && git -C presto checkout 11e207a668a34336ced1d8e492a1bd5849b96c4a
git clone https://github.com/nasaharvest/galileo.git && git -C galileo checkout 0f0b5b95ac81acef4b74cf4686dc877202f4541b
# Galileo nano ships with the repository; tiny and base weights come from https://huggingface.co/nasaharvest/galileo
for size in tiny base; do
  mkdir -p galileo/data/models/$size
  for f in config.json encoder.pt decoder.pt second_decoder.pt target_encoder.pt; do
    curl -L -o galileo/data/models/$size/$f https://huggingface.co/nasaharvest/galileo/resolve/main/models/$size/$f
  done
done
