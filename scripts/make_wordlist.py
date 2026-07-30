"""Build midpoint/words.txt, the pool of keys (run once; needs `pip install wordfreq`).

A key is a lowercase English word of 4-8 letters, ranked 300-5,000 in wordfreq's English list (common, but not a
function word), that GPT-2 encodes as one token both at the start of a line and after a space.
"""
import sys
from pathlib import Path

from tokenizers import ByteLevelBPETokenizer
from wordfreq import top_n_list

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from midpoint.gpt2 import _fetch  # noqa: E402

tok = ByteLevelBPETokenizer(str(_fetch("gpt2-vocab.json")), str(_fetch("gpt2-merges.txt")))
ranked = top_n_list("en", 5000)[300:]
words = sorted({w for w in ranked if 4 <= len(w) <= 8 and w.isascii() and w.isalpha() and w.islower()
                and len(tok.encode(w).ids) == 1 and len(tok.encode(" " + w).ids) == 1})
(ROOT / "midpoint" / "words.txt").write_text("\n".join(words) + "\n")
print(len(words), "words")
