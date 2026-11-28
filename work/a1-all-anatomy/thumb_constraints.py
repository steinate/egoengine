"""Native Worker thumb constraints, independent of episode/world geometry.

The distal two thumb joints must not be free ball joints.  This conservative
adapter uses MCP/IP hinges and leaves opposition at the CMC.  Axis calibration
is a rig/skin approximation, NOT a measurement of a person's anatomical axes.
See thumb-constraint-policy.json for sources and validation requirements.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class NativeThumb:
    def __init__(self, hand):
        self.ids = hand.ids[0]
        self.rest = hand.station[self.ids, :3, :3]
        v = hand.sk.points(hand.station)
        # Existing pad mask identifies the volar half of the native distal
        # thumb. Remove its longitudinal tip bias before deriving flexion.
        volar = v[hand.pads[0]].mean(0) - v[hand.sk.tip[0]].mean(0)
        self.axes = []
        for rotation in self.rest:
            longitudinal = rotation[:, 1]
            normal = volar - longitudinal * (volar @ longitudinal)
            if np.linalg.norm(normal) < 1e-5:
                raise ValueError('Degenerate native thumb pad calibration')
            axis = np.cross(longitudinal, normal)
            axis /= np.linalg.norm(axis)
            self.axes.append(rotation.T @ axis)
        self.axes = np.array(self.axes)
        self.low = np.deg2rad([-5., -5.])
        self.high = np.deg2rad([55., 63.])

    def project(self, parameters):
        """Keep the legacy rotvec serialization; enforce hinges in FK itself."""
        t = np.array(parameters, copy=True)
        thumb = t[6:15].reshape(3, 3)
        thumb[0] *= min(1., np.deg2rad(66.) / max(np.linalg.norm(thumb[0]), 1e-12))
        theta = np.sum(thumb[1:] * self.axes[1:], axis=1)
        thumb[1:] = np.clip(theta, self.low, self.high)[:, None] * self.axes[1:]
        return t

    def measure(self, relative_rotation):
        """Report off-hinge rotation and axial twist, rather than rotvec norm."""
        rv = Rotation.from_matrix(np.asarray(relative_rotation).reshape(-1, 3, 3)).as_rotvec()
        rv = rv.reshape(*np.shape(relative_rotation)[:-2], 3)
        flex = (rv[..., 1:, :] * self.axes[1:]).sum(-1)
        off = np.linalg.norm(rv[..., 1:, :] - flex[..., None] * self.axes[1:], axis=-1)
        return dict(flex_deg=np.rad2deg(flex), off_hinge_deg=np.rad2deg(off),
                    axial_component_deg=np.rad2deg(rv[..., 1:, 1]))

    def recipe(self):
        return dict(model='native-thumb-cmc3-mcp1-ip1-v1',
                    axes_local=self.axes.tolist(),
                    mcp_ip_bounds_deg=np.rad2deg(np.stack([self.low, self.high], 1)).tolist(),
                    axis_source='native rest skeleton and distal volar skin mask; requires visual QA',
                    clinical_axis_calibration=False)
