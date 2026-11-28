"""Selection order shared by the solver, per-frame audit and offline release."""
KNOB_TASK = 'rotate_the_left_hearth_right_arm_clockwise'
KNOB_FORCE_VALIDATED = 'knob-brake-184--8.0'
FITTERS = (
    'before', 'locked', 'after', 'refined', 'polished', 'finalfit', 'trajectory',
    'sequence', 'templates', 'axial', 'recombined', 'bridge', 'cloth_edge',
    'clavicle', 'endpoints', 'reach', 'materialfit', 'affinefit',
    'affinearm', 'affineshoulder', 'arm_bundle', 'arm_pen',
)
PEN_VARIANTS = tuple(
    prefix + str(i)
    for prefix, count in [('penaxis', 5), ('ulnar', 6), ('pinchroll', 6), ('penrelease', 8)]
    for i in range(count)
)
def selection_order(task):
    if task == 'pick_ham_sandwich_on_conveyor':
        return ('slice_shoulder', *FITTERS)
    if task == 'pick_the_package_on_conveyor':
        return ('parcel_glide', *FITTERS)
    if task == 'open_the_microwave_right_arm_part2':
        return ('outward_push', *FITTERS)
    if task == KNOB_TASK:
        return (KNOB_FORCE_VALIDATED, *FITTERS)
    if task == 'insert_the_markpen_in_penholder_right_arm':
        return FITTERS + PEN_VARIANTS
    return FITTERS
