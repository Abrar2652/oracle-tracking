#!/usr/bin/env bash
# Download the datasets. Official sources first; each step writes a marker file
# <name>.ok on success or <name>.fail on failure so the caller can fall back.
# Usage: scripts/download_data.sh <dataset_root> [step ...]
set -u
ROOT=${1:?dataset root}; shift
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=$HERE/.venv/bin/python
GDOWN=$HERE/.venv/bin/gdown
DL=$ROOT/downloads
mkdir -p "$DL"
STEPS=${*:-"mot17 mot20 visdrone_mot uavdt"}

mark() { # name status
  rm -f "$DL/$1.ok" "$DL/$1.fail"; touch "$DL/$1.$2"; echo "[$(date +%T)] $1 -> $2"
}

gd() { # drive_id out_file
  [ -s "$2" ] && return 0
  "$GDOWN" --id "$1" -O "$2.part" && mv "$2.part" "$2"
}

for s in $STEPS; do
case $s in
mot17)
  f=$DL/MOT17.zip
  { [ -s "$f" ] || curl -sS -fL --retry 5 -C - -o "$f" https://motchallenge.net/data/MOT17.zip; } \
    && unzip -tq "$f" >/dev/null && unzip -qn "$f" -d "$ROOT/MOT17" && mark mot17 ok || mark mot17 fail ;;
mot20)
  f=$DL/MOT20.zip
  { [ -s "$f" ] || curl -sS -fL --retry 5 -C - -o "$f" https://motchallenge.net/data/MOT20.zip; } \
    && unzip -tq "$f" >/dev/null && unzip -qn "$f" -d "$ROOT/MOT20" && mark mot20 ok || mark mot20 fail ;;
visdrone_mot)
  # Google Drive ids from the official VisDrone/VisDrone-Dataset README (Task 4: MOT)
  ok=1
  for pair in train:1-qX2d-P1Xr64ke6nTdlm33om1VxCUTSh val:1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu test-dev:14z8Acxopj1d86-qhsF1NwS4Bv3KYa4Wu; do
    n=${pair%%:*}; id=${pair#*:}; f=$DL/VisDrone2019-MOT-$n.zip
    gd "$id" "$f" && unzip -tq "$f" >/dev/null && unzip -qn "$f" -d "$ROOT/VisDrone2019-MOT" || ok=0
  done
  [ $ok = 1 ] && mark visdrone_mot ok || mark visdrone_mot fail ;;
uavdt)
  # Official UAVDT (UAV-benchmark-M) Google Drive ids from the project page
  ok=1
  gd 1m8KA6oPIRK_Iwt9TYFquC87vBc_8wRVc "$DL/UAV-benchmark-M.zip" && unzip -tq "$DL/UAV-benchmark-M.zip" >/dev/null \
    && unzip -qn "$DL/UAV-benchmark-M.zip" -d "$ROOT/UAVDT" || ok=0
  gd 19498uJd7T9w4quwnQEy62nxVlrEgmLJF "$DL/UAV-benchmark-MOTD_v1.0.zip" && unzip -tq "$DL/UAV-benchmark-MOTD_v1.0.zip" >/dev/null \
    && unzip -qn "$DL/UAV-benchmark-MOTD_v1.0.zip" -d "$ROOT/UAVDT" || ok=0
  [ $ok = 1 ] && mark uavdt ok || mark uavdt fail ;;
visdrone_mot_hf)
  # Fallback mirror (unofficial copy of the official zips): huggingface.co/datasets/vanthanh/VisDrone2019-MOT
  ok=1
  for n in train val test-dev; do
    f=$DL/VisDrone2019-MOT-$n.zip
    { [ -s "$f" ] || curl -sS -fL --retry 5 -C - -o "$f" "https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT/resolve/main/VisDrone2019-MOT-$n.zip"; } \
      && unzip -tq "$f" >/dev/null && unzip -qn "$f" -d "$ROOT/VisDrone2019-MOT" || ok=0
  done
  [ $ok = 1 ] && mark visdrone_mot ok || mark visdrone_mot fail ;;
uavdt_hf)
  # Fallback mirror: huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M
  ok=1
  for n in UAV-benchmark-M UAV-benchmark-MOTD_v1.0 M_attr; do
    f=$DL/$n.zip
    { [ -s "$f" ] || curl -sS -fL --retry 5 -C - -o "$f" "https://huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M/resolve/main/$n.zip"; } \
      && unzip -tq "$f" >/dev/null && unzip -qn "$f" -d "$ROOT/UAVDT" || ok=0
  done
  [ $ok = 1 ] && mark uavdt ok || mark uavdt fail ;;
esac
done
(cd "$DL" && sha256sum *.zip > SHA256SUMS 2>/dev/null)
touch "$DL/ALL_DONE"
