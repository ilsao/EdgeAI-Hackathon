"""Independent calibration text. Never import from a submission."""

import random
import string


def key(rng, length=6):
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(length))


def name(rng):
    parts = (
        "al",
        "bir",
        "con",
        "den",
        "ern",
        "fal",
        "gar",
        "hen",
        "ian",
        "jor",
        "kil",
        "lin",
        "mar",
        "nor",
        "ol",
        "pan",
        "qin",
        "ria",
        "san",
        "tom",
        "uli",
        "vin",
        "wren",
        "xer",
        "yin",
        "zat",
    )
    return "".join(rng.choices(parts, k=3)).title()


def make(tok, index, seed):
    rng = random.Random(seed + 123 * index)
    mode = index % 8
    size = [4300, 7500, 11500, 15600][(index // 8 + mode) % 4]
    header = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    header, end = header.split("CONTENT")
    rows = []
    for i in range(2000 if mode == 7 else 640):
        city, agent, depot = name(rng), name(rng), name(rng)
        price, batch, day = rng.randrange(1000, 10000), key(rng), rng.randrange(1, 29)
        if mode == 0:
            line = f"{city} received a shipment on the {day}th. The transaction was logged by {agent}, with tracking code {batch}."
            q, a = (
                f"What was the tracking code assigned to the shipment in {city}?",
                batch,
            )
        elif mode == 1:
            line = f"在{city}的檔案館，{agent} 於三月{day}日登記了 {price} 本書，預計送往 {depot}。"
            q, a = f"位於{city}的檔案館登記了多少本書？只寫數字。", str(price)
        elif mode == 2:
            line = f"The branch at {city} uses the warehouse in {depot}.\nThe manager at the {depot} warehouse is {agent}."
            q, a = f"Who manages the warehouse used by the {city} branch?", agent
        elif mode == 3:
            line = f"def {city.lower()}(record):\n    # owner: {agent}\n    return process(record, destination='{depot}', limit={price})\n"
            q, a = (
                f"In the function {city.lower()}, what is the value of the limit argument?",
                str(price),
            )
        elif mode == 4:
            line = f"{agent}'s first assignment was in {city}. After relocation in {2000 + day}, {agent} now lives near the river in {depot}."
            q, a = f"What city does {agent} currently live in?", depot
        elif mode == 5:
            line = f"{city} 的陶藝展覽由 {agent} 共同策劃。館長宣布展覽將在四月{day}號遷往 {depot}，原場館則進行翻修。"
            q, a = f"原在 {city} 舉行的陶藝展接下來會在哪個城市展出？", depot
        elif mode == 6:
            line = f"On May {day}, a field group in {city} catalogued {price} samples of clay. Their lead investigator, {agent}, requested a second opinion from the laboratory in {depot}."
            q, a = (
                f"Which scientist led the fieldwork involving clay collected in {city}?",
                agent,
            )
        else:
            line = f"{city} project diary — week {day}. {agent} made notes regarding the transport plan, local wildlife and the {depot} road."
            q, a = f"What week was recorded in the {city} project diary?", str(day)
        rows.append((line, q, a))
    if mode == 2:
        halves = [r[0].split("\n") for r in rows]
        for j in range(0, len(rows), 24):
            batch = halves[j : j + 24]
            chunk = [part for pair in batch for part in pair]
            rng.shuffle(chunk)
            for k in range(len(batch)):
                rows[j + k] = ("\n".join(chunk[2 * k : 2 * k + 2]), *rows[j + k][1:])
    if mode == 7:
        # Spread sparse identifiers among varied background prose.
        for j, (line, q, a) in enumerate(rows):
            background = rng.choice(
                [
                    "A coastal path was opened in June.",
                    "The inn's owner was planning a meeting.",
                    "This site has six trails leading across the ridge.",
                    "We found that the main reserve had been closed for repairs.",
                ]
            )
            if j % 29 == 5:
                rows[j] = (
                    line
                    + f" The inspection passphrase is {key(rng, 4)}-{rng.randrange(1000, 9999)}.",
                    q,
                    a,
                )
            else:
                rows[j] = (background, None, None)
    doc = header + "\n".join(r[0] for r in rows)
    encoded = tok(doc, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids[:size]
    assert len(ids) == size
    count = (
        doc[: encoded.offset_mapping[size - 1][1]].count("\n") - header.count("\n")
    ) // (2 if mode == 2 else 4 if mode == 3 else 1)
    if mode == 2:
        count = count // 24 * 24
    pool = [r for r in rows[:count] if r[1]]
    probes = []
    for at in (0.13, 0.50, 0.88):
        line, q, a = pool[int(len(pool) * at)]
        if mode == 7:
            q = (
                "What is the inspection passphrase in the project diary for "
                + line.split()[0]
                + "?"
            )
            a = line.split()[-1][:-1]
        suffix = (
            "\n\n"
            + q
            + (
                "\n只提供答案。"
                if mode in (1, 5)
                else "\nGive only the answer, with no explanation."
            )
            + end
        )
        probes.append((tok.encode(suffix, add_special_tokens=False), a))
    return ids, probes
