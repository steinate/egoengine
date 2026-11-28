"""Collect actual table meshes in one Isaac process; no animations are edited."""
import json,sys,traceback,gc
from pathlib import Path


def main(manifest_path,output):
    entries=json.loads(Path(manifest_path).read_text())
    out=Path(output);out.mkdir(exist_ok=True,parents=True)
    sys.argv=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=4']
    from omni.isaac.kit import SimulationApp
    app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','multi_gpu':False})
    from scene_table_probe import export_table
    result={}
    try:
        for key,row in entries.items():
            try:
                report=export_table(row['stage'],out/key/'table-probe.npz')
                result[key]=dict(status='actual_table_exported_not_motion_validated',**report)
            except Exception:
                result[key]=dict(status='export_failed',error=traceback.format_exc())
            (out/'index.json').write_text(json.dumps(result,indent=2))
            print('TABLE_PROGRESS',len(result),len(entries),key,result[key]['status'],flush=True)
            gc.collect()
    finally:app.close()


if __name__=='__main__':main(*sys.argv[1:])
