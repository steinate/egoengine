"""Resolve a grasp's interaction without silently defaulting to event zero."""
import json,re
from pathlib import Path
import numpy as np
from prepare import A


def resolve_event(key,seed):
    path=A/'affordance-review'/key/seed
    row=json.loads((A/key/'task.json').read_text())
    with np.load(path) as z:
        if 'event_index' in z:
            event=int(z['event_index'])
        else:
            match=re.search(r'(?:^|/)event-(\d+)-',str(seed))
            if match:event=int(match.group(1))
            elif len(row['events'])==1:event=0
            else:raise ValueError('Ambiguous multi-event grasp: explicit event_index required: '+str(path))
        if not 0<=event<len(row['events']):raise ValueError('Grasp event outside task event list')
        actual=row['events'][event]
        if 'event_object' in z and str(z['event_object'])!=str(actual.get('object',actual.get('link'))):
            raise ValueError('Grasp object does not match the selected episode event')
        if 'event_side' in z and str(z['event_side'])!=actual['side'][0].upper():
            raise ValueError('Grasp side does not match the selected episode event')
    return event
