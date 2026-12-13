# v13_r180 — OJ 180.36x / 96.16 (passing)


= v12_f176vf100 (OJ 184x / 94.81) with one change: allocate() byte limit divisor 1752 -> 1712
(tight 1780 -> 1740), i.e. ~2.6% more bytes for residual rows. Everything else identical.

Local, question deferred (lost = base right -> compressed wrong):
  tfkl top-1 vs v12: lbx +0.15, il +0.07; KL and dNLL slightly better.
  two-process: lbx lost 22 (v12 22), il lost 9 (v12 6), RULER lost 10 (v12 11).
Checks lbfull + lbzh ALL PASS; edge OK (S=32000 peak +15.6 GiB, same as v12).
Upload only compress.py and assets.pt.

sha256:
fd57ddd76e689ad2fda6238c79c529c29a5c906d03afff80f0bce02ea03415a6  compress.py
ae070b99e1df22648ecc7b55dc50eff9c12fe6e9071aec583c7d885007496a19  assets.pt
