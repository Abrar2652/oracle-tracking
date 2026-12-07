#!/usr/bin/env bash
# Clone TrackEval, patch removed NumPy aliases (np.float/np.int/np.bool), fetch its example data.
set -e
cd "$(dirname "$0")/.."
mkdir -p third_party
[ -d third_party/TrackEval ] || git clone -q https://github.com/JonathonLuiten/TrackEval third_party/TrackEval
grep -rlE "np\.(float|int|bool)\b" third_party/TrackEval/trackeval | xargs -r sed -i -E 's/\bnp\.(float|int|bool)\b/\1/g'
[ -d third_party/TrackEval/data ] || (cd third_party/TrackEval && curl -sfL -o data.zip https://omnomnom.vision.rwth-aachen.de/data/TrackEval/data.zip && unzip -q data.zip && rm data.zip)
(cd third_party/TrackEval && git rev-parse HEAD > ../TrackEval.commit)
# SORT reference implementation (GPL-3.0; cloned, not vendored)
[ -d third_party/sort ] || git clone -q https://github.com/abewley/sort third_party/sort
(cd third_party/sort && git rev-parse HEAD > ../sort.commit)
# sort.py selects the TkAgg backend at import; headless nodes need Agg
sed -i "s/matplotlib.use('TkAgg')/matplotlib.use('Agg')/" third_party/sort/sort.py
