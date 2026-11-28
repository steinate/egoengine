"""Pinned upstream DiffContact with an exact Torch K=1 adapter.

Only function definitions are loaded, unchanged, from the vendored MIT source.
This does not load ContactOpt's MANO model or learned contact network. Contact
targets must be supplied by the task's geometric affordance policy.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def knn_points(p1, p2, K=1, return_nn=True):
    if K != 1 or not return_nn:
        raise ValueError('The native adapter supports the upstream K=1 calls only')
    # Detached nearest-neighbour selection, differentiable gathered positions,
    # matching KNN's piecewise gradient. Chunk to bound GPU working memory.
    indices = []
    with torch.no_grad():
        for part in p1.split(256, dim=1):
            indices.append(torch.cdist(part, p2).argmin(dim=2))
    idx = torch.cat(indices, dim=1)
    nearest = p2.gather(1, idx[..., None].expand(-1, -1, 3))
    return ((p1-nearest)**2).sum(-1, keepdim=True), idx[..., None], nearest[:, :, None]


def load():
    directory = Path(__file__).parent/'vendor/contactopt'
    provenance = json.loads((directory/'provenance.json').read_text())
    env = dict(torch=torch, pytorch3d=SimpleNamespace(ops=SimpleNamespace(knn_points=knn_points)))
    for filename, allowed in [('util.py', {'batched_index_select'}),
                              ('diffcontact.py', {'capsule_sdf', 'sdf_to_contact',
                               'calculate_contact_capsule', 'calculate_penetration_cost'})]:
        data = (directory/filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == provenance['files']['contactopt/'+filename]
        tree = ast.parse(data)
        selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in allowed]
        assert {node.name for node in selected} == allowed
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(directory/filename), 'exec'), env)
    return SimpleNamespace(**env), provenance


if __name__ == '__main__':
    dc, provenance = load()
    # Contact and penetration on an analytic horizontal surface, plus gradients.
    obj = torch.tensor([[[-.003, 0., 0.], [0., 0., 0.], [.003, 0., 0.]]])
    normal = torch.zeros_like(obj); normal[..., 2] = 1
    hand = torch.tensor([[[0., 0., .0005], [0., 0., .010], [0., 0., -.004]]], requires_grad=True)
    _, contact = dc.calculate_contact_capsule(hand, torch.zeros_like(hand), obj, normal)
    pen = dc.calculate_penetration_cost(hand, torch.zeros_like(hand), obj, normal, torch.zeros(1), 0)
    assert contact[0, 0] > contact[0, 1] and pen[0, 2] > .0019 and pen[0, 0] == 0
    (contact.sum()+pen.sum()).backward()
    assert torch.isfinite(hand.grad).all() and hand.grad.abs().max() > 0
    print(json.dumps(dict(commit=provenance['commit'], contact=contact.detach().tolist(),
                         penetration=pen.detach().tolist(), gradient_finite=True)))
