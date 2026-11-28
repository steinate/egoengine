"""Interpret the sampled gravity experiment only for lifted rigid objects."""
def load_required(windows,group):
    return any((e.get('object') or e.get('mode')=='food' and e.get('link')) and e.get('vertex') is None and e.get('mode') not in ('press','push') and (group!='关节机构操作' or e.get('mode')=='food') for e in windows)
def load_issue(record,worker):
    if not record or record.get('worker')!=worker or record.get('schema')!=2:return '待核实本版离桌支撑'
    for event in record['events']:
        if 'error' in event:return '承力测量未完成'
        n=event['tested'];low,high=event['stable']
        if n>=6 and low/n<.80 and high/n<.90:return '离桌时多数或部分抽样帧缺少可平衡重力的接触'
    return ''
