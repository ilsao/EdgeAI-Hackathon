# v12_f176vf100 — OJ 184x / 94.81 (not passing)


ilsao fit176 (exp/asciibase64 6ec714d, OJ 183x / 93.67) +
1. reserve 16 -> 96 bytes/token for full-INT4 rows.
2. Residual-row priority x2 for digit tokens and capitalized-word tokens (classes from the tokenizer vocabulary).
3. Sketch-only V rows filled with the full prediction (x1.0 instead of x0.85).
4. S < 2048: store raw bf16 (fit176 crashes for S <= ~1025).

Local, question deferred, two-process harness (lost = base right -> compressed wrong):
  lbx 531: fit176 contains 91.7 / lost 28; this 96.4 / lost 22; v68 keep 20% (OJ 98.98) 96.4 / lost 24
  il 222:  p175 lost 10; this lost 6; v68 keep 20% lost 10
  RULER 280: p175 98.4 / lost 7; this 96.8 / lost 11 (extra losses mostly vt, where base is right on 12/40)
Checks lbfull + lbzh ALL PASS; edge S=1..24000 OK (S=32000 peak +15.6 GiB, same as fit176).
Upload only compress.py and assets.pt.

sha256:
28b39f435855ea390e6c561e54f4ea2d4a35444ae79a5ea186a541d2d682ff16  compress.py
ae070b99e1df22648ecc7b55dc50eff9c12fe6e9071aec583c7d885007496a19  assets.pt
