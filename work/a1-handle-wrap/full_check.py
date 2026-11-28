import sys
requested=[a for a in sys.argv[1:] if a.startswith('pour_water')]
from bake import *
from gate import qualify
from accept import check
for k in requested:
    review(k,v);qualify(k,v);print(k,check(k,v),flush=True)
