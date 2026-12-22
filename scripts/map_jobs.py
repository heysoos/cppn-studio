"""Prints the trial jobs of map_trial.py batch, one JSON a line: python scripts/map_jobs.py SET > jobs"""
import json, sys
S = {"default-3": "def", "Hypnosis": "hyp", "Flanders Fields": "fla"}
def job(name, target, start, goal, steps=400, train=None, anchor=0.0, snaps=()): print(json.dumps(dict(snaps=snaps, name=name, target=target, start=start, steps=steps, goal=goal, train=train or {}, anchor=anchor)))
P = {  # pairing: (target, goal), the design's defaults
    "text-detail": ("text", {"map_from": "a", "map_to": "detail"}),
    "bright-detail": ("portrait", {"map_from": "brightness", "map_to": "detail"}),
    "bright-colour": ("portrait", {"map_from": "brightness", "map_to": "colour"}),
    "edges-edges": ("cat", {"map_from": "edges", "map_to": "edges", "map_reach": "local"}),
    "direction": ("swirl", {"map_from": "direction", "map_to": "direction"}),
    "bright-local": ("portrait", {"map_from": "brightness", "map_to": "brightness", "map_reach": "local"}),
}
if __name__ == "__main__":
    if sys.argv[1] == "pilot":  # the design as written: either as |r|, no floor, Enough 0.6
        for p, (t, g) in P.items():
            for s, k in S.items(): job(f"pilot.{p}.{k}", t, s, {**g, "map_either": "smooth", "map_floor": 0.0})
    if sys.argv[1] == "strong":  # both ways, asked for nearly all of it, with the floor
        for s, k in S.items():
            for p, (t, g) in P.items():
                for sign in ("positive", "negative"):
                    if p != "direction" or sign == "positive": job(f"strong.{p}.{sign[:3]}.{k}", t, s, {**g, "map_sign": sign, "map_goal": 0.95}, 600)
    if sys.argv[1] == "fine":  # detail read finer, and trained closer
        for p in ("text-detail", "bright-detail"):
            t, g = P[p]
            for s, k in (("default-3", "def"), ("Hypnosis", "hyp"), ("Acid", "acid")):
                for scale in (0.004, 0.007):
                    job(f"fine.{p}.{scale}.{k}", t, s, {**g, "map_sign": "positive", "map_goal": 0.95, "map_scale": scale}, 600, {"resolution": 256})
    if sys.argv[1] == "either":  # which way "either" goes, and how soon
        for p in ("text-detail", "bright-colour", "edges-edges", "bright-local"):
            t, g = P[p]
            for s, k in S.items():
                for e in ("smooth", "lock") + (("window",) if g.get("map_reach") else ()): job(f"either.{p}.{e}.{k}", t, s, {**g, "map_either": e, "map_goal": 0.95}, 300)
    if sys.argv[1] == "final":  # the matrix the strips show, then the questions about the design
        ALL = {**S, "default-21": "def21"}
        SAME = {"map_sign": "positive", "map_goal": 0.95}
        FINE, R256 = {"map_scale": 0.004}, {"resolution": 256}
        def m(p, s, tag="map", steps=600, train=None, anchor=0.0, **more):
            t, g = P[p]; d = p.endswith("detail")
            job(f"{tag}.{p}.{ALL[s]}", t, s, {**g, **SAME, **(FINE if d else {}), **more}, steps, {**(R256 if d else {}), **(train or {})}, anchor)
        for s in ("default-3", "Flanders Fields", "default-21", "Hypnosis"):
            for p in P: m(p, s)
        for s, k in ALL.items():
            for t in ("text", "portrait", "cat", "swirl"): job(f"image.{t}.{k}", t, s, {"kind": "image"}, 600, R256 if t == "text" else {})
        two = ("default-3", "Flanders Fields")
        for p in P: m(p, "default-3", "asdesigned", map_sign="either", map_either="smooth", map_floor=0.0, map_goal=0.6, map_scale=0.01)
        for p in ("bright-colour", "bright-local"): m(p, "Hypnosis", "lr10", train={"lr": 1e-2})
        for e in (0.6, 0.75):
            for p in ("text-detail", "bright-colour", "edges-edges", "bright-local"):
                for s in two: m(p, s, f"enough{e}", map_goal=e)
        for p in ("bright-colour", "edges-edges"):
            for s in two: m(p, s, "nofloor", map_floor=0.0)
        for w in (1.0, 10.0):
            for p in ("text-detail", "bright-colour"): m(p, "default-3", f"anchor{w:g}", anchor=w)
        for p in ("text-detail", "bright-colour", "edges-edges", "bright-local"):
            for s in two + ("default-21",):
                for e in ("smooth", "lock"): m(p, s, f"either-{e}", 300, map_sign="either", map_either=e)
        for s in two: m("edges-edges", s, "either-window", 300, map_sign="either", map_either="window")
    if sys.argv[1] == "endless":  # no stopping score, no step limit, as when someone just lets it run
        SAME, D = {"map_sign": "positive", "map_goal": 1.0}, {"map_scale": 0.004}
        snaps = (100, 300, 600, 1500, 3000)
        def e(p, s, tag="endless", w=1.0, anchor=0.0):
            t, g = P[p]; d = p.endswith("detail")
            job(f"{tag}.{p}.{S[s]}", t, s, {**g, **SAME, **(D if d else {}), "weight": w}, 3000, {"resolution": 256} if d else {}, anchor, snaps)
        for p in ("bright-colour", "edges-edges", "bright-local"):
            for s in ("Flanders Fields", "default-3"): e(p, s)
        for p in ("bright-colour", "edges-edges"):
            for s in ("Flanders Fields", "default-3"): e(p, s, "endless-held", 0.3, 3.0)
        e("text-detail", "default-3")
        e("bright-colour", "default-3", "endless-low", 0.1)
