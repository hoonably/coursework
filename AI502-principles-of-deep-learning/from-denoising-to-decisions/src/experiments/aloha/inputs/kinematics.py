"""Convert ALOHA joint-space commands to gripper-site positions in mm."""

from hashlib import sha256
from xml.etree import ElementTree

import numpy as np

ALOHA_XML_SHA256 = "e4810a8ada3aeb7c245d524327e803657e9c8c980386041a6fef2c2ed99fe5bf"
JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")


class AlohaKinematics:
    """Gripper-site FK for the pinned MuJoCo Menagerie ALOHA model, in mm."""

    def __init__(self, path):
        xml = path.read_bytes()
        if sha256(xml).hexdigest() != ALOHA_XML_SHA256:
            raise ValueError("Use the pinned Menagerie aloha/aloha.xml listed in the protocol")
        root = ElementTree.fromstring(xml)
        defaults = root.find("default/default[@class='vx300s']")
        default_axis = defaults.find("joint").attrib["axis"]
        self.axes = np.array(
            [
                np.fromstring(
                    defaults.find(f"default[@class='{name}']/joint").get("axis", default_axis), sep=" "
                )
                for name in JOINTS
            ]
        )
        self.positions = []
        self.sites = []
        for arm in ("left", "right"):
            offsets = []
            for name in JOINTS:
                body = next(
                    b for b in root.iter("body") if b.find(f"joint[@name='{arm}/{name}']") is not None
                )
                offsets.append(np.fromstring(body.attrib["pos"], sep=" "))
            self.positions.append(np.array(offsets))
            site = root.find(f".//site[@name='{arm}/gripper']")
            self.sites.append(np.fromstring(site.attrib["pos"], sep=" "))

    def __call__(self, actions):
        if actions.shape[-1] != 14 or not np.isfinite(actions).all():
            raise ValueError("Expected finite left/right six-joint commands plus one gripper per arm")
        positions = []
        for arm in range(2):
            # The base pose is constant within each arm, so a per-arm rigid
            # transform cancels in comparisons of the same arm's positions.
            point = np.broadcast_to(self.sites[arm], (*actions.shape[:-1], 3))
            for index in reversed(range(len(JOINTS))):
                angle = actions[..., arm * 7 + index, None]
                axis = self.axes[index]
                cos = np.cos(angle)
                point = (
                    self.positions[arm][index]
                    + cos * point
                    + np.sin(angle) * np.cross(axis, point)
                    + (1 - cos) * np.sum(axis * point, axis=-1, keepdims=True) * axis
                )
            positions.append(point * 1000)
        return np.stack(positions, axis=-2)
