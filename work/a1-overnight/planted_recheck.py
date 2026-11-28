from planted_stance import *
for k in TASKS:
    try:
        if not worker_path(k,VERSION).is_file():continue
        evaluate(k,VERSION);assess((VERSION,k));audit_part((k,VERSION));support((k,VERSION));build(k,VERSION);print('DONE',k,summarize(k,VERSION)['geometry_reasons'],flush=True)
    except Exception:print(k,traceback.format_exc(),flush=True)
