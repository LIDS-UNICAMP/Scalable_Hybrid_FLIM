"""LEMONADE-style warm start + network morphisms for MO-DEHB (opt-in YAML ``lemonade:``).

Elsken, Metzen & Hutter, "Efficient Multi-objective Neural Architecture Search via Lamarckian
Evolution" (ICLR 2019, arXiv 1804.09081). Three pieces, all inactive unless
``lemonade.enabled: true`` (search.yaml top level, translated to ``search.lemonade``):

1. **Warm start** (``seed_genome`` + ``descendants``): the initial population gets one coherent
   hybrid SPiFiL seed (default: the best small remote_sensing SPiFiL, widths
   40-80-152-152-152-312, conv k3, relu, batch norm, max-pool on layers 1-4 = pools
   2-2-2-2-1-1 of ``hyb_ssl_encoder_remote_sensing_jaci.yaml``) plus ``n_descendants`` children,
   each = seed + ONE morphism.
2. **Network morphisms as mutation operators** (``morph`` / ``random_morph``): child = parent
   architecture + one of

   * ``deepen``  : insert a width-preserving layer (cout = cin, no pool, kernel 3, no residual:
                   the identity-shaped insertion of LEMONADE's "insert layer") after layer p-1;
   * ``widen``   : multiply the width of one layer by a factor (monotonic repair widens the next);
   * ``residual``: add a skip connection to one layer (i > 0; SPiFiL 1x1 projection on mismatch);
   * ``kernel``  : change the kernel size of one layer.

   With probability ``morph_prob`` an offspring is a morphism of the DE target instead of a DE
   mutant (``morph_random_fill``: also for the random fill of the lowest-fidelity rung, parent =
   a random member of the first non-dominated front).
3. **Lamarckian inheritance** (``inherit_spec``): the child reuses the parent's TRAINED blocks
   for the unchanged leading layers (``reusable_prefix``); only new/changed layers (and every
   layer after the first change, whose input changed) get SPiFiL init + the per-layer local AE.
   Passed to the evaluator as ``ctx["inherit"] = {"checkpoint", "n_blocks", ...}``
   (``run_search.Evaluator._grow(inherit=...)``); absent = original behaviour.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, List, Optional, Tuple

import numpy as np

from architecture_search.strategies.modehb import modehb as M
from architecture_search.strategies.modehb import external_seed as ES, strata as S
from architecture_search.strategies.modehb.modehb import N_LAYERS, arch_hash, encode, nondominated_fronts, repair
from architecture_search.strategies.modehb.external_seed import (  # noqa: F401  (shared block inheritance)
    LAYER_KEYS, _layer, inherit_spec, load_inherited_blocks, pick_parent_checkpoint, reusable_prefix)

MORPHISMS = ("deepen", "widen", "residual", "kernel")

DEFAULT_SEED = dict(widths=[40, 80, 152, 152, 152, 312], conv="conv", kernel=3, activation="relu",
                    norm="batch", pool=["max", "max", "max", "max", "none", "none"], residual=False,
                    softhebb=False, pooling="gem", ssl="lejepa", reg="sigreg", embed_dim=1280,
                    ae_target="pixel", projector=False, protect="full", ae_schedule=None,
                    spifil_images_per_class=None)
DEFAULTS = dict(enabled=False, seed=None, seeds=None, n_descendants=5, morph_prob=0.5, morph_random_fill=True,
                operators=list(MORPHISMS), widen_factors=[1.25, 1.5, 2.0], kernels=[3, 5, 7],
                inherit=True, inherit_fidelity="le_child", max_tries=8, cmax=1024,
                # opt-in: Net2Net-style inheritance (external_seed.grow_blocks): widen keeps the trained
                # filters + new SPiFiL filters (consumer columns 0), deepen inserts an identity layer,
                # kernel growth zero-pads; layers after a change are reused instead of re-fitted
                function_preserving=False)


def lemonade_config(cfg: Optional[dict]) -> Optional[dict]:
    """Normalised config, or None when absent/disabled (original MO-DEHB)."""
    if not cfg or not cfg.get("enabled"):
        return None
    out = {**DEFAULTS, **cfg}
    # ``seeds`` (list) = several warm-start seeds; ``seed`` (one mapping) kept as a shorthand
    raw = list(cfg.get("seeds") or []) or [cfg.get("seed") or {}]
    out["seeds"] = [{**DEFAULT_SEED, **(s or {})} for s in raw]
    out["seed"] = out["seeds"][0]
    bad = [o for o in out["operators"] if o not in MORPHISMS]
    if bad or not out["operators"]:
        raise ValueError(f"lemonade.operators: {bad or 'empty'} not in {MORPHISMS}")
    if out["inherit_fidelity"] not in ("le_child", "max"):
        raise ValueError("lemonade.inherit_fidelity must be 'le_child' or 'max'")
    return out


def _per_layer(v, n):
    return list(v) if isinstance(v, (list, tuple)) else [v] * n


def seed_genome(lc: dict, seed: int, repair: Callable[[dict], dict], n_layers: int = 8,
                spec: Optional[dict] = None) -> dict:
    """A hybrid SPiFiL warm-start genome (``spec``, default the first seed), repaired with ``repair``."""
    s = spec if spec is not None else lc["seed"]
    w = [int(c) for c in s["widths"]]
    d = len(w)
    if not 1 <= d <= n_layers:
        raise ValueError(f"lemonade.seed.widths: depth {d} not in 1..{n_layers}")
    per = {k: _per_layer(s[k], d) for k in ("conv", "kernel", "activation", "norm", "pool", "residual", "softhebb")}
    layers = []
    for i in range(n_layers):
        j = min(i, d - 1)       # inactive layers: copy of the last active one
        layers.append({"channels": w[j], "kernel": int(per["kernel"][j]), "conv": per["conv"][j],
                       "residual": bool(per["residual"][j]), "activation": per["activation"][j],
                       "norm": per["norm"][j], "pool": per["pool"][j] if i < d else "none",
                       "softhebb": bool(per["softhebb"][j])})
    g = {"init": "spifil", "seed": int(seed), "depth": d, "layers": layers,
         **{k: s[k] for k in ("ssl", "reg", "embed_dim", "pooling", "ae_target", "projector", "protect")}}
    if s.get("ae_schedule"):
        g["ae_schedule"] = s["ae_schedule"]
    if s.get("spifil_images_per_class"):
        g["spifil_images_per_class"] = int(s["spifil_images_per_class"])
    return repair(g)


def _plain_genome(genome: dict) -> dict:
    """``genome`` without the external-seed marker (what a morphed child is compared against)."""
    return {k: v for k, v in genome.items() if k != "external"}


def widths(genome: dict) -> List[int]:
    return [int(L["channels"]) for L in genome["layers"][:int(genome["depth"])]]


def morph(genome: dict, op: str, rng, lc: dict, *, max_depth: int = 8) -> Optional[Tuple[dict, dict]]:
    """``genome`` + one morphism ``op`` (NOT repaired). None when ``op`` is not applicable."""
    g = copy.deepcopy(genome)
    g.pop("external", None)          # a morphed child is a normal genome (inherits via ctx["inherit"])
    d = int(g["depth"])
    layers = g["layers"]
    if op == "deepen":
        if d >= max_depth:
            return None
        p = int(rng.integers(1, d + 1))          # insert at position p (after layer p-1)
        prev = layers[p - 1]
        new = {**prev, "channels": int(prev["channels"]), "pool": "none", "residual": False,
               "kernel": 3, "softhebb": False}
        g["layers"] = layers[:p] + [new] + layers[p:]
        g["layers"] = g["layers"][:len(layers)]
        g["depth"] = d + 1
        return g, {"morphism": "deepen", "layer": p}
    if op == "widen":
        j = int(rng.integers(d))
        c = int(layers[j]["channels"])
        f = float(rng.choice([float(x) for x in lc["widen_factors"]]))
        nc = min(int(lc["cmax"]), max(c + 1, int(math.ceil(c * f))))
        if nc <= c:
            return None
        layers[j]["channels"] = nc
        return g, {"morphism": "widen", "layer": j, "from": c, "to": nc}
    if op == "residual":
        cands = [i for i in range(1, d) if not layers[i].get("residual")]
        if not cands:
            return None
        j = int(rng.choice(cands))
        layers[j]["residual"] = True
        return g, {"morphism": "residual", "layer": j}
    if op == "kernel":
        j = int(rng.integers(d))
        k0 = int(layers[j]["kernel"])
        ks = [int(k) for k in lc["kernels"] if int(k) != k0]
        if not ks:
            return None
        k = int(rng.choice(ks))
        layers[j]["kernel"] = k
        return g, {"morphism": "kernel", "layer": j, "from": k0, "to": k}
    raise ValueError(f"unknown morphism {op!r}")


def random_morph(parent: dict, rng, lc: dict, repair: Callable[[dict], dict], *,
                 max_depth: int = 8) -> Tuple[Optional[dict], Optional[dict]]:
    """Repaired child = parent + one random applicable morphism that SURVIVES the repair
    (the architecture must change). Returns (child, info) or (None, None) after ``max_tries``."""
    h0 = M.arch_hash(_plain_genome(parent))
    ops = list(lc["operators"])
    for _ in range(int(lc["max_tries"])):
        op = ops[int(rng.integers(len(ops)))]
        out = morph(parent, op, rng, lc, max_depth=max_depth)
        if out is None:
            continue
        child = repair(out[0])
        if M.arch_hash(child) == h0:
            continue
        info = {**out[1], "n_reuse": reusable_prefix(parent, child),
                "parent_widths": widths(parent), "child_widths": widths(child)}
        return child, info
    return None, None


def descendants(seed: dict, n: int, rng, lc: dict, repair: Callable[[dict], dict], *,
                max_depth: int = 8, op_offset: int = 0) -> List[Tuple[dict, dict]]:
    """``n`` distinct children of the seed, each = seed + one morphism (operators cycled from
    ``operators[op_offset]``)."""
    out, seen = [], {M.arch_hash(_plain_genome(seed))}
    ops = list(lc["operators"])
    tries = 0
    while len(out) < int(n) and tries < 8 * max(int(n), 1):
        op = ops[(tries + int(op_offset)) % len(ops)]
        tries += 1
        m = morph(seed, op, rng, lc, max_depth=max_depth)
        if m is None:
            continue
        child = repair(m[0])
        h = M.arch_hash(child)
        if h in seen:
            continue
        seen.add(h)
        out.append((child, {**m[1], "n_reuse": reusable_prefix(seed, child),
                            "parent_widths": widths(seed), "child_widths": widths(child)}))
    return out


class LemonadeSearch(M.MODEHB):
    """MO-DEHB + LEMONADE (YAML ``lemonade:``): warm start + network morphisms + Lamarckian inheritance.
    Never active unless ``lemonade.enabled`` (otherwise plain MODEHB)."""

    def _configure(self, sc):
        self.lemonade = lemonade_config(self.cfg.get("lemonade"))
        self._lineage = {}          # arch_hash(initial morphed child) -> (parent genome, morphism info)

    def _seeded_initial(self, pop, ext):
        if self.lemonade is None:
            return super()._seeded_initial(pop, ext)
        return self._lemonade_initial(pop, ext)

    def _seed_vector(self, g, fid):
        lin = self._lineage.get(arch_hash(g)) if self.lemonade is not None else None
        if lin is not None:                    # morphed descendant of the warm-start seed
            self._pending_inherit = self._inherit_for(lin[0], g, fid, lin[1])
            self._last_op.update({"morphism": lin[1].get("morphism"), "n_reuse": lin[1].get("n_reuse"),
                                  "inherited": self._pending_inherit is not None})
        return super()._seed_vector(g, fid)

    def _random_fill_child(self, glob, fid, tstrat):
        if (self.lemonade is not None and glob and self.lemonade.get("morph_random_fill")
                and self.rng.random() < float(self.lemonade["morph_prob"])):
            gl = [m for m in glob if m.get("stratum") == tstrat] or glob
            front = nondominated_fronts(np.array([m["F"] for m in gl]))[0]
            return self._morph_child(gl[int(self.rng.choice(front))], fid, tstrat, "random_fill")
        return None

    def _target_child(self, tgt, fid, tstrat):
        if self.lemonade is not None and self.rng.random() < float(self.lemonade["morph_prob"]):
            return self._morph_child(tgt, fid, tstrat, "de_target")   # child = DE target + one morphism
        return None

    def _morph_repair(self, g):
        """Repair of a morphed child: no projection to a category (it would rescale every width
        and destroy the reusable prefix), only the cap + the memory/SPiFiL repairs."""
        g = repair(g, **self.repair_kw)
        if self.strat is None:
            return g
        g = S.enforce_cap(g, self.strat, self._rep, self.rng if hasattr(self, "rng") else
                          np.random.default_rng([int(self.cfg["seed"]), 0x1E30]), count=self.param_fn)
        return self._rep(g)

    def _lemonade_initial(self, pop, ext=()):
        """[seeds] + pyramid seeds + the seeds' morphed descendants: the warm-start seeds go first
        (calibration representatives of their categories, trained before their descendants, which
        then inherit their blocks); the descendants (round-robin over the seeds) go last.
        ``ext``: external-seed genomes (external_seed.py), put before the YAML seeds (also parents)."""
        lc = self.lemonade
        rep = self._morph_repair
        seeds, seen = [], set()
        for g in ext:
            if arch_hash(g) not in seen:
                seen.add(arch_hash(g))
                seeds.append(g)
        for spec in lc["seeds"]:
            g = seed_genome(lc, int(self.cfg["seed"]), rep, n_layers=N_LAYERS, spec=spec)
            if arch_hash(g) not in seen:
                seen.add(arch_hash(g))
                seeds.append(g)
        rng = np.random.default_rng([int(self.cfg["seed"]), 0x1E30])
        n = int(lc["n_descendants"])
        kids = []
        for j, sd in enumerate(seeds):
            share = n // len(seeds) + (1 if j < n % len(seeds) else 0)
            off = j if j < len(ext) else 0         # external seeds: operators rotate across the seeds
            for child, info in descendants(sd, share, rng, lc, rep, max_depth=int(self.cfg["max_depth"]),
                                              op_offset=off):
                if arch_hash(child) not in seen:
                    seen.add(arch_hash(child))
                    self._lineage[arch_hash(child)] = (sd, info)
                    kids.append(child)
        return seeds + [g for g in pop if arch_hash(g) not in seen] + kids

    def _inherit_for(self, parent, child, fid, info=None):
        """``ctx["inherit"]`` for a morphed child (None: nothing reusable / parent not trained).
        ``lemonade.function_preserving`` (opt-in) + morphism ``info``: Net2Net-style inheritance
        (external_seed.grow_blocks), ``layer_map`` = child layer -> parent layer / identity / fresh."""
        if self.lemonade is None or not self.lemonade.get("inherit"):
            return None
        if self.lemonade.get("function_preserving") and info is not None:
            lm = ES.morph_layer_map(parent, child, info)
            job = pick_parent_checkpoint(self._find(parent, role="search"), fid,
                                            self.lemonade["inherit_fidelity"])
            spec = inherit_spec(job, max(1, sum(isinstance(x, int) for x in lm)))
            if spec is not None:
                spec.update(layer_map=lm, parent_layers=ES.active_layers(parent))
            return spec
        n = reusable_prefix(parent, child)
        if n < 1:
            return None
        job = pick_parent_checkpoint(self._find(parent, role="search"), fid,
                                        self.lemonade["inherit_fidelity"])
        return inherit_spec(job, n)

    def _morph_child(self, parent_member, fid, tstrat, kind):
        """(vector, genome, op) of a morphism of ``parent_member``, or None."""
        child, info = random_morph(parent_member["genome"], self.rng, self.lemonade, self._morph_repair,
                                      max_depth=int(self.cfg["max_depth"]))
        if child is None:
            return None
        child["init"] = parent_member["genome"]["init"]
        self._pending_inherit = self._inherit_for(parent_member["genome"], child, fid, info)
        op = {"type": "morph", "via": kind, "target_stratum": tstrat, "parent_stratum": parent_member.get("stratum"),
              "parent": parent_member["cand_id"], **info,
              "inherit": ({k: v for k, v in self._pending_inherit.items() if k != "effective_specs"}
                          if self._pending_inherit else None)}
        return encode(child, **self.enc_kw).tolist(), child, op
