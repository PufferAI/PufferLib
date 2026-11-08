#!/usr/bin/env python3
# Grafts a trained checkpoint onto an appended observation and action space: the trainer's
# flat fp32 checkpoint holds its parameters in registration order with no biases (src/
# algo.cu weights_create): the encoder (hidden x obs), the decoder ((logits + 1) x hidden,
# the value last) and the MinGRU layers (3 hidden x hidden each). New trailing observation
# features get zero encoder columns; new logits get decoder rows before the value row, all
# zero but the given "none" row, a constant c: the MinGRU's output is never negative, so
# that logit is c * sum(h) >= 0 and the new head starts on "none". floor14 at 459M on a
# real-game episode, with bombs and The D6 legal throughout: c 0.06 gives "none" a median
# share of 0.997 (p05 0.93), a use about every 4 s (c 0.035 pressed one in 13 decisions)
#
# The optimizer sidecar (OLD.bin.opt, src/pufferl.cu puf_save_optimizer: six int64s, then
# the Muon momentum over the parameters in the checkpoint's layout and the Adam head's
# moments) is grafted the same way, the new parameters' momentum zero, so the warm start
# keeps the schedule's position and momentum (without it the trainer starts its optimizer
# and schedule over: the full learning rate on a trained policy)
#
# python3 ocean/isaac/isaac_graft.py OLD.bin NEW.bin --obs 3332 3360 --logits 14 18 \
#     --none 14
# python3 ocean/isaac/isaac_graft.py OLD.bin NEW.bin --obs 3360 4344 --logits 18 18
#     (observation only: no new logit, no --none)
import argparse
import os
from array import array


def graft(w, h, obs, logits, none, c):
    (o0, o1), (l0, l1) = obs, logits
    enc, dec, rest = w[:h * o0], w[h * o0:h * o0 + (l0 + 1) * h], w[h * o0 + (l0 + 1) * h:]
    out = array("f")
    for r in range(h):
        out.extend(enc[r * o0:(r + 1) * o0])
        out.extend([0.0] * (o1 - o0))
    out.extend(dec[:l0 * h])
    for k in range(l0, l1):
        out.extend([c if k == none else 0.0] * h)
    out.extend(dec[l0 * h:])
    out.extend(rest)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--obs", type=int, nargs=2, required=True, metavar=("OLD", "NEW"))
    ap.add_argument("--logits", type=int, nargs=2, required=True, metavar=("OLD", "NEW"))
    ap.add_argument("--none", type=int, help="the new head's none logit (new logits only)")
    ap.add_argument("--c", type=float, default=0.06)
    a = ap.parse_args()
    h, (o0, o1), (l0, l1) = a.hidden, a.obs, a.logits
    assert o1 >= o0 and l1 >= l0 and (o1, l1) != (o0, l0)
    assert l1 == l0 or (a.none is not None and l0 <= a.none < l1)
    w = array("f")
    with open(a.old, "rb") as f:
        w.frombytes(f.read())
    gru = a.layers * 3 * h * h
    assert len(w) == h * o0 + (l0 + 1) * h + gru, "not a %dx%d checkpoint" % (o0, l0)
    out = graft(w, h, a.obs, a.logits, a.none, a.c)
    for size in (h * o1, (l1 + 1) * h, 3 * h * h):
        assert size % 8 == 0, "the allocator pads regions to 16 bytes of bf16"
    with open(a.new, "wb") as f:
        out.tofile(f)
    print("%s: obs %d -> %d, logits %d -> %d, %d floats" % (a.new, o0, o1, l0, l1, len(out)))
    if not os.path.exists(a.old + ".opt"):
        return
    head, rest = array("q"), array("f")
    with open(a.old + ".opt", "rb") as f:
        head.frombytes(f.read(6 * 8))
        rest.frombytes(f.read())
    n_mb, n_vb = head[4], head[5]
    assert len(rest) == n_mb + n_vb and n_mb == len(w), "an optimizer for another model"
    # the Adam head's moments (when the head has any) would need the new logits' rows too
    assert l1 == l0 or n_vb == 1, "new logits with an Adam head"
    mom = graft(rest[:n_mb], h, a.obs, a.logits, a.none, 0.0)
    head[4] = len(mom)
    with open(a.new + ".opt", "wb") as f:
        head.tofile(f)
        mom.tofile(f)
        rest[n_mb:].tofile(f)
    print("%s.opt: epoch %d, step %d" % (a.new, head[1], head[2]))


if __name__ == "__main__":
    main()
