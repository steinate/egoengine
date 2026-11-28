from cup_pinch_screen import *
if __name__=='__main__':
    j=int(sys.argv[1]);f=Path(sys.argv[2]);stage=sys.argv[3]
    jobs=[(f,j,.65,.05,gain,False,stage) for gain in (3.5,5.,7.5)]
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(simulate_seed,jobs):print(r['side'],r['pinch_newtons'],r['trial'],flush=True)
