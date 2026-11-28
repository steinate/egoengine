from check_slice import k,v
from accept import check,render
fail=check(k,v)
if fail:raise RuntimeError(fail)
render([(k,v)])
