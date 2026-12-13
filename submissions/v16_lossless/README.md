# v16_lossless — v13 (OJ 180.36x / 96.16) + lossless wire re-coding (v15) + template edge reference

- decompress() output is bit-identical to v13 (24 LongBench + 8 RULER items, 0 mismatches).
- v15 wire format (static-table rANS for PQ / sketch / edge / detail, best generic codec
  for the rest) plus: the first three positions are the fixed chat-template prefix, so
  their INT8 edge rows and fp16 steps are coded as a difference to a reference in
  assets.pt (edge_ref / edge_ref_s, taken from generic calibration dumps). If the prefix
  differs, the difference is still coded exactly (and the plain coding is used when smaller).
- compress() decodes its own output and falls back to the plain v13 packet on any mismatch.
- Local ratio: LongBench 190.9x, RULER 191.6x, generic 192.0x (v13 180.3x, v15 188x).
- checks.py ALL PASS; edge lengths OK up to 24000 (32000 exceeds the local 12 GiB
  memory threshold exactly as v13 does).
