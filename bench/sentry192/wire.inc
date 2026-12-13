def compact_wire(wire, payload):
    # Preserve all allocation decisions. Only re-code logical fields once
    # the final corrections have been chosen.
    fields = list(wire)
    shift, scale = fields[-1]
    fields[-1] = best_compress(shift), scale
    for j,x in [(6,payload[0][0][1][0]), (8,payload[0][1][1])]:
        if 2000 <= len(x) <= 32767:
            candidate = nibble_encode(x)
            if archive_size(candidate) < archive_size(fields[j]):
                fields[j] = candidate
    return tuple(fields)

