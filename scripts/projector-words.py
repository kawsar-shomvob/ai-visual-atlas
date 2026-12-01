#!/usr/bin/env python3
"""Build public/data/projector/words.json: real word vectors for hand-grouped words.

    scripts/.venv/bin/python scripts/projector-words.py

Source model: minishlab/potion-base-8M (model2vec static embeddings, MIT licence).
The word lists below are written by hand. Each word is kept only if the model's
tokenizer maps it to a single vocabulary token, so the vector is the model's own
output for that exact word. Vectors come straight from StaticModel.encode(); they
are not edited. For file size they are stored as int8 with one global scale.
"""
import base64
import json
from pathlib import Path

import numpy as np
from model2vec import StaticModel

MODEL = "minishlab/potion-base-8M"
OUT = Path(__file__).resolve().parent.parent / "public" / "data" / "projector" / "words.json"

CATEGORIES = {
    "animals": """dog cat horse cow pig sheep goat chicken duck goose rabbit mouse rat squirrel deer bear wolf fox lion
        tiger leopard elephant giraffe zebra monkey gorilla kangaroo camel donkey dolphin whale shark seal octopus crab
        lobster fish salmon frog snake lizard turtle crocodile eagle hawk owl parrot pigeon crow swan penguin bee ant
        spider butterfly beetle mosquito worm snail bat hippo rhino cheetah bull hen""",
    "colours": """red blue green yellow orange purple pink brown black white gray grey silver gold violet indigo
        turquoise crimson scarlet maroon beige tan cyan magenta lavender teal olive navy lime coral ivory amber bronze
        azure""",
    "countries": """france germany italy spain portugal england scotland ireland netherlands belgium switzerland
        austria sweden norway denmark finland poland russia ukraine greece turkey egypt morocco nigeria kenya ethiopia
        ghana china japan korea india pakistan indonesia thailand vietnam iran iraq israel brazil argentina chile peru
        colombia mexico canada cuba australia venezuela bolivia ecuador uruguay philippines malaysia bangladesh nepal
        afghanistan syria jordan lebanon algeria tunisia libya sudan somalia uganda tanzania zimbabwe angola""",
    "capital cities": """paris berlin rome madrid lisbon london dublin edinburgh amsterdam brussels bern vienna
        stockholm oslo copenhagen helsinki warsaw moscow athens ankara cairo rabat abuja nairobi accra beijing tokyo
        seoul delhi islamabad jakarta bangkok hanoi tehran baghdad jerusalem brasilia santiago lima bogota ottawa havana
        canberra caracas quito montevideo manila dhaka kathmandu kabul damascus amman beirut algiers tunis tripoli
        khartoum mogadishu kampala washington budapest prague bucharest sofia belgrade""",
    "professions": """doctor nurse teacher professor engineer scientist lawyer judge soldier pilot farmer baker
        butcher chef waiter cook driver mechanic carpenter plumber electrician painter artist musician singer actor
        dancer writer author poet journalist editor photographer designer architect accountant banker manager secretary
        clerk cashier merchant dentist surgeon pharmacist firefighter sailor captain priest politician mayor librarian
        tailor barber gardener fisherman miner guard detective spy programmer analyst consultant therapist""",
    "numbers": """one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
        seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million
        billion trillion first second third fourth fifth sixth seventh eighth ninth tenth zero half double triple dozen""",
    "foods": """bread butter cheese milk egg rice pasta pizza burger sandwich soup salad steak beef pork lamb bacon
        sausage ham tuna apple banana grape lemon peach pear cherry strawberry blueberry mango pineapple melon
        watermelon coconut tomato potato carrot onion garlic cabbage lettuce cucumber pepper corn bean pea mushroom
        spinach broccoli cauliflower pumpkin sugar salt honey chocolate candy cake cookie pie yogurt coffee tea juice
        wine beer soda cereal noodle taco curry sushi""",
    "emotions": """happy sad angry afraid scared joy fear anger love hate surprise disgust pride shame guilt envy
        jealous lonely anxious worried nervous calm excited bored tired proud hopeful grateful sorrow grief delight
        despair misery bliss cheerful gloomy furious annoyed upset depressed content relieved confused curious
        embarrassed ashamed amused thrilled terrified frightened glad""",
    "verbs": """run walk jump swim fly climb crawl dance sing talk speak say tell ask answer think know understand
        learn teach study read write draw paint build make create destroy break fix open close push pull throw catch
        hit kick eat drink sleep wake sit stand give take bring carry hold buy sell pay earn spend save win lose play
        work rest travel visit meet help send receive""",
    "body parts": """head face eye ear nose mouth tongue tooth teeth lip chin cheek forehead neck throat shoulder arm
        elbow wrist hand finger thumb nail chest back stomach belly waist hip leg knee ankle foot toe heel skin bone
        muscle heart lung liver kidney brain blood vein hair beard skull rib spine""",
}

model = StaticModel.from_pretrained(MODEL)

words, cats, dropped, seen = [], [], [], set()
for cat, text in CATEGORIES.items():
    for w in text.split():
        if w in seen:
            dropped.append((w, "duplicate"))
            continue
        pieces = model.tokenizer.encode(w, add_special_tokens=False).tokens
        if pieces != [w]:
            dropped.append((w, "not a single token: " + " ".join(pieces)))
            continue
        seen.add(w)
        words.append(w)
        cats.append(cat)

vectors = np.asarray(model.encode(words), dtype=np.float32)
assert vectors.shape == (len(words), model.dim)
assert np.isfinite(vectors).all()

scale = float(np.abs(vectors).max() / 127.0)
q = np.clip(np.round(vectors / scale), -127, 127).astype(np.int8)
err = np.abs(q.astype(np.float32) * scale - vectors).max()

names = list(CATEGORIES.keys())
doc = {
    "id": "words",
    "title": "Words",
    "description": f"{len(words)} common English words in {len(names)} hand-made groups, as vectors from a small real embedding model ({model.dim} dimensions).",
    "source": f"{MODEL} (model2vec static word embeddings, MIT licence). Word groups chosen by hand.",
    "license": "MIT",
    "model": MODEL,
    "n": len(words),
    "dims": int(model.dim),
    "labelColumn": "word",
    "colorColumn": "category",
    "meta": {"word": words, "category": cats},
    "encoding": "i8-base64",
    "scale": scale,
    "vectors": base64.b64encode(q.tobytes()).decode("ascii"),
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
counts = {n: cats.count(n) for n in names}
print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(words)} words x {model.dim} dims)")
print("per category:", counts)
print(f"int8 scale {scale:.6f}, max abs quantisation error {err:.5f}")
print(f"dropped {len(dropped)}:", "; ".join(f"{w} ({why})" for w, why in dropped))
