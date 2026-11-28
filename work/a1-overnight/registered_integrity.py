"""Reject scene replacements that change the source mechanism trajectory."""
def check_receipt(r):
    if r.get('kind')=='hinge':
        return r['max_rotation_error_rad']<1e-5 and r['source_angle_error_rad']<1e-5 and r['max_root_matrix_error']<1e-7 and bool(r['angle_sha256'])
    return r['maximum_change_in_slider_displacement_m']<1e-5
