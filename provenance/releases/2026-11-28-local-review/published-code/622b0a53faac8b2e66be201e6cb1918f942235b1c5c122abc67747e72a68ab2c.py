"""From the extracted IK zip run: python methods/cube_verify_replay.py (MuJoCo 3.3.1, NumPy, SciPy)."""
from pathlib import Path
import json
import numpy as np
from dynamic_passive import simulate
def main():
    pkg=Path(__file__).resolve().parents[1]/'cube-contact'
    for hand in ('L','R'):
        with np.load(pkg/f'load-{hand}.npz') as data: model=dict(data)
        control={key:(val+[3,0,0] if key.startswith('after_pos_') else val) for key,val in model.items()}
        lifted=simulate(model,mu=.65,stage='full')
        empty=simulate(control,mu=.65,stage='full')
        print(json.dumps({'hand':hand,'hand_driven':lifted,'no_hand':empty}))
        assert lifted['passed'] and not empty['passed'] and empty['object_rise_mm'] < 1
if __name__=='__main__':main()
