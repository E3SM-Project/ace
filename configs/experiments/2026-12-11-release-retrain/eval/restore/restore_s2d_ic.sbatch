#!/bin/bash
# Restore the S2D initial conditions (and the old gate summary) of the hist-v2026.10 campaign from HPSS into this campaign.
# The tars have no index (see the MANIFEST header), so each needed tar is streamed whole and only the listed members kept.
#   data_001.tar (r3-033-s2d, 274 GB stream): s2d/ic/{A,forcing,199005,maps,validation,oos/0051,oos/0151,oos/0251}
#   data_006.tar (r3-000-top): gates-summary.txt (old campaign's per-epoch gate table, for reference rows)
# Output: eval/restore/old-runs/<path as archived>. Verified against the manifest md5 column at the end.
#SBATCH -q xfer
#SBATCH -t 12:00:00
#SBATCH -J jrestore
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/restore/restore-%j.out
set -uo pipefail
D=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/restore
M=/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/notes/archive-survey/hpss-manifests
OUT=$D/old-runs; mkdir -p "$OUT"; cd "$OUT"
H=/home/m/mahf708/hist-v2026.10
# progress: count bytes read from HPSS and log every 5 min (job 63076999 hung 6 h with no output and no way to tell)
meter() { python3 -c '
import sys, time
n = 0; t0 = t = time.time(); out = sys.stdout.buffer; inp = sys.stdin.buffer
while True:
    b = inp.read(1 << 22)
    if not b: break
    out.write(b); n += len(b)
    if time.time() - t > 300:
        t = time.time(); print(f"progress {sys.argv[1]} {n/1e9:.1f} GB {n/1e6/(t-t0):.0f} MB/s", file=sys.stderr, flush=True)
print(f"progress {sys.argv[1]} done {n/1e9:.1f} GB", file=sys.stderr, flush=True)
' "$1"; }

echo "$(date -Is) data_006 gates-summary.txt"
hsi -q "get - : $H/r3-000-top/data_006.tar" | meter data_006 | tar -xf - --occurrence=1 gates-summary.txt; echo "rc=$?"

echo "$(date -Is) data_001 s2d/ic subset"
hsi -q "get - : $H/r3-033-s2d/data_001.tar" | meter data_001 | tar -xf - --wildcards \
  's2d/ic/A/*' 's2d/ic/forcing/*' 's2d/ic/199005/*' 's2d/ic/maps/*' 's2d/ic/validation/*' \
  's2d/ic/oos/0051/*' 's2d/ic/oos/0151/*' 's2d/ic/oos/0251/*'
echo "rc=$? $(date -Is)"

echo "verify md5 against manifests"
bad=0; n=0
while IFS=$'\t' read -r tar path bytes mtime md5 link; do
  [ "$link" != "-" ] && continue
  case "$path" in
    gates-summary.txt|s2d/ic/A/*|s2d/ic/forcing/*|s2d/ic/199005/*|s2d/ic/maps/*|s2d/ic/validation/*|s2d/ic/oos/0[012]51/*) ;;
    *) continue ;;
  esac
  n=$((n + 1))
  got=$(md5sum "$path" 2>/dev/null | cut -d' ' -f1)
  [ "$got" = "$md5" ] || { echo "BAD $path"; bad=$((bad + 1)); }
done < <(grep -h -v '^#' $M/r3-033-s2d.MANIFEST.txt $M/r3-000-top.MANIFEST.txt | grep -v '^tar	')
echo "VERIFY files=$n bad=$bad $(date -Is)"
