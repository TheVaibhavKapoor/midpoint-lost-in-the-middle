#!/usr/bin/env bash
# Usage: bash teaser.sh WORKDIR   (needs WORKDIR/timeline.json and voice.wav from narrate.py)
set -euo pipefail
W=$1; HERE=$(cd "$(dirname "$0")" && pwd)
M="$W/music_only"; mkdir -p "$M"; cp "$W/timeline.json" "$M/"
python3 -c "
import wave,sys
w=wave.open('$W/voice.wav'); p=w.getparams(); n=w.getnframes(); w.close()
o=wave.open('$M/voice.wav','wb'); o.setparams(p); o.writeframes(b'\x00\x00'*n); o.close()"
python3 "$HERE/mix_narrated.py" "$M"                      # music bed with nothing to duck under
node "$HERE/teaser.js" "$W"
N=$(ls "$W/tframes" | wc -l); D=$(python3 -c "print($N/30)")
ffmpeg -loglevel error -y -framerate 30 -i "$W/tframes/f%05d.png" -ss 18.5 -i "$M/mix.wav" \
  -af "afade=t=in:d=0.5,afade=t=out:st=$(python3 -c "print($D-2)"):d=2" -c:v libx264 -crf 20 -pix_fmt yuv420p \
  -c:a aac -b:a 192k -t "$D" -movflags +faststart "$HERE/../assets/midpoint-teaser.mp4"
echo "teaser: $D s"
