from pad_probe import *
p=Path(sys.argv[1]);z=np.load(p/'worker.npz');cfg=json.loads((p/'config.json').read_text());h=np.load(A/'a1-renderpeople-sample/prior.npz')
force=float(sys.argv[2]) if len(sys.argv)>2 else 3.5
r={e['object']:measure(z,A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/e['object'],e,h,e['side'],force,whole_hold=True,feedback=True) for e in cfg['slice_pinch']['events']}
(p/('feedback-carry-'+str(force)+'.json')).write_text(json.dumps(r,indent=2));print(r)
