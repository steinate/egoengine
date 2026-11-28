"""Episode-local geometry evidence for every unapproved interaction.

These measurements propose contact families, not grasp certificates. Handle
holes, moving links and container rims require part geometry and cannot be
inferred reliably from a global PCA box. No motion or gallery is modified.
"""
from refine import *
from candidate_provenance import source_snapshot, file_receipt


def describe(field):
    cell = np.argwhere(abs(field.d) < .0015)
    if len(cell) < 50:
        return dict(status='insufficient_surface_samples', sample_count=len(cell))
    rng = np.random.default_rng(12917)
    if len(cell) > 20000: cell = cell[rng.choice(len(cell), 20000, replace=False)]
    points = cell/field.scale+field.lo
    center = np.median(points, axis=0)
    values, axes = np.linalg.eigh(np.cov((points-center).T))
    axes = axes[:, ::-1]
    if np.linalg.det(axes) < 0: axes[:, -1] *= -1
    projected = (points-center)@axes
    bounds = np.percentile(projected, [1, 99], axis=0)
    lengths = bounds[1]-bounds[0]
    # Circular cross sections are evidence beyond a long bounding box. Keep
    # the raw residuals because tapered, hollow and composite parts can fail.
    slices = []
    for frac in [.25, .5, .75]:
        loc = bounds[0,0]+frac*lengths[0]
        sel = abs(projected[:,0]-loc) < max(.002, lengths[0]*.035)
        yz = projected[sel, 1:]
        if len(yz) < 20: continue
        A = np.c_[2*yz, np.ones(len(yz))]
        fit = np.linalg.lstsq(A, (yz*yz).sum(1), rcond=None)[0]
        radius = np.linalg.norm(yz-fit[:2], axis=1)
        median = np.median(radius)
        slices.append(dict(axial_fraction=frac, center_pca_m=fit[:2].tolist(),
            radius_m=float(median), relative_radial_error_p90=float(np.percentile(abs(radius-median),90)/max(median,1e-6)), samples=len(yz)))
    families = []
    if lengths[0] > 2.8*max(lengths[1],1e-6) and lengths[1] < .045:
        families.append('slender_precision_pinch')
    if lengths[2] < .025 and lengths[1] > 2.5*max(lengths[2],1e-6):
        families.append('opposed_flat_pads')
    if slices and max(s['relative_radial_error_p90'] for s in slices)<.15 and lengths[1]<.10:
        families.append('cylindrical_wrap')
    # Palmar contact is only a fallback hypothesis, never a geometric label.
    families.append('opposed_surface_or_palmar_candidate')
    return dict(status='measured_not_contact_validated', sample_count=len(points),
        center_object_m=center.tolist(), principal_axes_object=axes.tolist(),
        robust_extents_m=lengths.tolist(), circular_sections=slices,
        geometry_candidate_families=families,
        frame_policy='local object frame; transform by the current episode pose',
        caveats=['PCA sign and symmetric axes are ambiguous; orient using operator reach and task semantics',
                 'Global shape does not prove handle, rim, opening or load-bearing affordance'])


def main():
    root=dest/'affordance-review'; approved=read(root/'human-approval.json')
    snapshot,sha=source_snapshot(root); result=[]
    for row in read(dest/'index.json'):
        key=row['key']
        if key in approved: continue
        fields=sources(row); events=[]
        cfgpath=root/'configs'/(key+'.json'); cfg=read(cfgpath)
        assert hashlib.sha256((dest/key/'worker.npz').read_bytes()).hexdigest()==cfg['parent_worker_sha256']
        for j,event in enumerate(row['events']):
            f=fields.get(j)
            if isinstance(f,Field):
                info=describe(f)
                path=field_path(row,j,event)
                info['geometry_input']=file_receipt(path)
                info['recorded_object_transforms_sha256']=hashlib.sha256(f.T.tobytes()).hexdigest()
            elif f is not None:
                info=dict(status='deformable_material_coordinates_required', geometry_type='recorded_surface_patch')
            else:
                info=dict(status='missing_part_geometry', reason='Do not replace a missing moving link by a task-wide box')
            info.update(event=j,side=event['side'],object=event.get('object',event.get('link')),
                        source_frame_interval=[event['start'],event['end_exclusive']])
            events.append(info)
        report=dict(task=key,source_snapshot=snapshot,source_snapshot_sha256=sha,events=events,
                    status='geometry_evidence_only_not_accepted')
        cfg['affordance_geometry']=report
        cfgpath.write_text(json.dumps(cfg,ensure_ascii=False,indent=2));result.append(report)
        print(key,','.join(e['status'] for e in events),flush=True)
    assert len(result)==79
    (root/'geometry-inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
