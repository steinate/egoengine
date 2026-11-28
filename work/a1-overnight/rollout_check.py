"""Recheck the solved native motion and regenerate the passive geometry after sampled control refinement."""
import sys
arguments=tuple(sys.argv[1:])
from qualification import *
from support_test import run_one
from parts import audit_part
from carry_probe import build
from paired_probe import prepare
if __name__=='__main__':
    k=next(s for s in arguments if s in plan);v=next(s for s in arguments if s.startswith('overnight_rollout') or s=='overnight_carry_hand');evaluate(k,v);assess((v,k));audit_part((k,v));run_one((k,v));print(k,summarize(k,v)['geometry_reasons'])
    if k.startswith(('insert_the','hang_the_cup')):
        prepare(k,v)
        if k.startswith('hang_the_cup'):
            from whole_scene import inspect
            inspect(k,v)
    else:build(k,v)
