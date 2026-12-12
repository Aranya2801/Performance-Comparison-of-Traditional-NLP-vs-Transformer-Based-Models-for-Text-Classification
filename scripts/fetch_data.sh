#!/usr/bin/env bash
# Downloads the raw datasets into data/raw/ and checks them against the
# sha256 sums the experiments were run with.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw && cd data/raw

GH=https://raw.githubusercontent.com
get() { [ -f "$1" ] || curl -fsSL -o "$1" "$2"; }

# AG News, CharCNN release (Zhang et al., 2015)
get ag_train.csv  $GH/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv
get ag_test.csv   $GH/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv
# SST-2 sentence level (Socher et al., 2013)
for s in train dev test; do
  get sst2_$s.tsv $GH/clairett/pytorch-sentiment-classification/master/data/SST2/$s.tsv
done
# IMDB 50k reviews (Maas et al., 2011), both halves in one csv
get imdb.csv $GH/Ankit152/IMDB-sentiment-analysis/master/IMDB-Dataset.csv

sha256sum -c <<'EOF'
521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699  ag_test.csv
76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e  ag_train.csv
dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2  imdb.csv
eddea6b39e601dd4e7a672b53cc40fdf6019fa80522f351206c24340ca5d9359  sst2_dev.tsv
831169c7e2e429d6026e1bdbb542f33b636e3e596caad9602ebc953c205928b7  sst2_test.tsv
ec192f833a64da08f475488a77b0d0b47db47acd0f458bd18433fc793b569920  sst2_train.tsv
EOF
