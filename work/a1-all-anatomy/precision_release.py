"""Bounded native-hand release after the recorded contact event.

An experimental candidate only. Source object transforms, clock and cameras
are immutable; no body or bone translations are used to hide reach error.
"""
from precision_motion import *
from native_hand_motion import interpolate_shapes
from native_hand_self import palm_hits
from torso_fit import cloud, clearance
from candidate_provenance import source_snapshot, file_receipt
from candidate_event import resolve_event


def run(key, seed, filename):
    c = PinchMotion(key, resolve_event(key, seed))
    out = dest/'affordance-review'/key
    cf = dict(np.load(out/seed)); source = dict(np.load(out/filename))
    x = source['local'].astype(float).copy(); original = x.copy()
    W = source['world_transform']; G = fk(x, parents, W)
    u, e, w = jids(c.s); S = G[c.b-1, u, :3, 3]
    receipt = read(out/(Path(seed).stem+'-gpu-reach-dense.json'))
    flex, dev = receipt['candidate_wrist_limits_deg']; roll = receipt['candidate_forearm_limit_deg']
    reach = np.load(out/(Path(seed).stem+'-gpu-reach.npz'))
    arm = reach['arm'][0, -1].copy(); first = G[c.b-1, u, :3, :3]
    Hlast = G[c.b-1, w].copy()
    relative = np.linalg.inv(c.O[c.b-1])@Hlast
    aperture_delta = np.linalg.inv(cf['M'])@cf['open_M']
    n = len(x)-c.b
    if n < 2:
        raise ValueError('No recorded release interval available')
    opening_frames = min(24, max(8, n//2))
    retreat_frames = max(1, n-opening_frames)
    # Retreat from the object, biased upward to avoid the insertion support.
    away = unit(Hlast[:3, 3]-c.O[c.b-1, :3, 3])
    away = unit(away + np.array([0., 0., 1.]))
    support = float(((np.argwhere(c.field.d < 0)/c.field.scale+c.field.lo)
                     @c.O[c.a, :3, :3].T+c.O[c.a, :3, 3])[:, 2].min())
    other = [Field(p) for p in (dest/'fields/a1-hoi-quality'/key/'objects').glob('*/field.npz')
             if p.parent.name != c.ev['object']]
    reports = []
    for f in range(c.b, len(x)):
        t = f-c.b+1
        opened = float(ease(np.clip(t/opening_frames, 0, 1)))
        retreat = float(ease(np.clip((t-opening_frames)/retreat_frames, 0, 1)))
        # Once released, the passive object can fall into its holder. Do not
        # chase that settling motion with the arm or reattach it to the hand.
        hand = Hlast
        aperture = hand@aperture_delta
        target = hand[:3, 3]*(1-opened)+aperture[:3, 3]*opened+away*.065*retreat
        orientation = sequence_slerp(hand[None, :3, :3], aperture[None, :3, :3], np.array([[opened]]))[0]
        shape = interpolate_shapes(rest[c.ids, :3, :3], cf['open_shape'], cf['shape'], [1-opened], c.s)[0]
        local = rest.copy(); local[c.ids, :3, :3] = shape
        B = c.station.copy()
        for j in c.ids.ravel(): B[j] = B[parents[j]]@local[j]
        vertices = c.sk.points(B)*.001

        def pose(p):
            U = mats(p[:3])@first
            bend, r, fl, de = np.deg2rad(p[3:])
            el = rest[e, :3, :3]@axisrot([1, 0, 0], bend)@axisrot(unit(rest[w, :3, 3]), r)
            wr = rest[w, :3, :3]@axisrot([0, 0, 1], fl)@axisrot([1, 0, 0], de)
            E = S+U@rest[e, :3, 3]; P = E+U@el@rest[w, :3, 3]
            return U, el, wr, E, P, U@el@wr

        def residual(p):
            U, el, wr, E, P, R = pose(p); v = vertices@R.T+P
            distance = c.sd((v-c.O[f, :3, 3])@c.O[f, :3, :3]*1000)
            scene = [min(0., field.query(v[None], np.array([f])).min()+.0005)*5000 for field in other]
            trial = x[f:f+1].copy()
            trial[0,u,:3,:3] = G[f,parents[u],:3,:3].T@U
            trial[0,e,:3,:3] = el; trial[0,w,:3,:3] = wr
            trial[0,c.ids,:3,:3] = shape
            gg = fk(trial, parents, W)
            body = min(0., float(clearance(cloud(gg,c.s,2),gg[:,names.index('Spine02')])[0])-.008)*20000
            return np.r_[(P-target)*3500, matrot(orientation.T@R)*220,
                         np.minimum(np.sort(distance)[:20]+.5-opened, 0)*15,
                         np.minimum(np.sort(v[:, 2]-support)[:20]-.0005, 0)*5000,
                         scene, body, p[:3]*15, (p[3:]-arm)*.15]

        lo = np.r_[[-.02]*3, np.maximum([32, -roll, -flex, -dev], arm-2)]
        hi = np.r_[[.02]*3, np.minimum([126, roll, flex, dev], arm+2)]
        fit = least_squares(residual, np.r_[[0., 0., 0.], np.clip(arm, lo[3:]+1e-6, hi[3:]-1e-6)],
                            bounds=(lo, hi), max_nfev=55, diff_step=.0005, x_scale='jac')
        U, el, wr, E, P, R = pose(fit.x); first = U; arm = fit.x[3:]
        x[f, u, :3, :3] = G[f, parents[u], :3, :3].T@U
        x[f, e, :3, :3] = el; x[f, w, :3, :3] = wr; x[f, c.ids, :3, :3] = shape
        reports.append(dict(frame=f, opening=opened, retreat=retreat, wrist_error_mm=float(np.linalg.norm(P-target)*1000)))
    assert np.array_equal(x[:c.b], original[:c.b])
    assert np.array_equal(x[:, :, :3, 3], original[:, :, :3, 3])
    g = fk(x, parents, W); frames = np.arange(c.b, len(x))
    d = c.field.query(whole_skin(g[frames], c.sk), frames)*1000
    policy = dict(wrist_flex=[-flex, flex], wrist_dev=[-dev, dev], forearm=[-roll, roll])
    q, bad = limits(x, g, c.s, policy)
    snapshot, sha = source_snapshot(dest/'affordance-review')
    name = Path(filename).stem+'-release'
    np.savez_compressed(out/(name+'.npz'), **dict(source, local=x.astype(source['local'].dtype)))
    result = dict(status='requires_full_scene_and_visual_validation', frames=reports,
        candidate_input=file_receipt(out/filename), grasp_input=file_receipt(out/seed),
        source_snapshot=snapshot, source_snapshot_sha256=sha,
        opening_frames=opening_frames, retreat_distance_m=.065,
        cross_frames=np.flatnonzero(hits_all(g, c.sk)).tolist(),
        native_palm_cross_frames=np.flatnonzero(palm_hits(g, c.sk)).tolist(),
        bad_frames=int(bad.sum()), release_depth_max_mm=float(max(0, -d.min())),
        torso_max_mm={s:float(max(0, -clearance(cloud(g,s,2),g[:,names.index('Spine02')]).min())*1000) for s in 'LR'},
        elbow=q['肘横移'], motion=motion(g, x)[c.s],
        peak_joint_step_deg=max(peakrot(x[:,j,:3,:3]) for j in [u,e,w,*c.ids.ravel()]),
        loaded_frames_unchanged=True, body_and_bone_translations_unchanged=True)
    (out/(name+'.json')).write_text(json.dumps(result))
    print({k:v for k,v in result.items() if k!='frames'}, flush=True)


if __name__ == '__main__': run(*sys.argv[1:])
