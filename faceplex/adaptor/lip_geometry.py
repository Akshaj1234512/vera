"""Measure Kian's skinned lip seam and FLAME's matching inner-lip aperture."""

import mujoco
import numpy as np
from scipy.optimize import LinearConstraint, lsq_linear, minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


FLAME_UPPER = (61, 62, 63)
FLAME_LOWER = (67, 66, 65)
# The three stations cover the central speaking aperture, away from the commissures.
RIM_STATIONS = np.array([-.010, 0., .010])
SIDE_STATIONS = np.array([-.017, -.015, *RIM_STATIONS, .015, .017])
CENTRAL = slice(2, 5)
CLOSED_GAP_M = .0005
CONTACT_WINDOW_M = .002
LIP_SLIDES = ("upper_lip_raise", "upper_lip_left", "upper_lip_right",
              "lower_lip_drop", "lower_lip_left", "lower_lip_right")


def flame_lip_gap(local_landmarks):
    """Signed vertical inner-lip opening in metres, in the FLAME head frame."""
    return local_landmarks[..., FLAME_UPPER, 1] - local_landmarks[..., FLAME_LOWER, 1]


class LipRim:
    """Evaluate just the bound skin vertices at the scan's external/oral join."""

    def __init__(self, model, stations=RIM_STATIONS):
        outer, inner = model.skin("face_skin").id, model.skin("mouth_inner").id
        start = model.skin_vertadr[outer]
        finish = start + model.skin_vertnum[outer]
        inner_start = model.skin_vertadr[inner]
        face = model.skin_vert[start:finish]
        mouth = model.skin_vert[inner_start:inner_start + model.skin_vertnum[inner]]
        distance = cKDTree(mouth).query(face)[0]
        first = model.skin_boneadr[outer]
        bones = range(first, first + model.skin_bonenum[outer])
        weights = np.zeros((len(bones), len(face)))
        for row, bone in enumerate(bones):
            offset = model.skin_bonevertadr[bone]
            end = offset + model.skin_bonevertnum[bone]
            weights[row, model.skin_bonevertid[offset:end]] = model.skin_bonevertweight[offset:end]
        bodies = model.skin_bonebodyid[list(bones)]
        jaw_weights = weights[np.flatnonzero(bodies == model.body("jaw").id).item()]
        rim = (distance < 1e-6) & (face[:, 0] > .078) & (np.abs(face[:, 2] + .049) < .003)
        indices, blend = [], []
        for layer in (jaw_weights < .15, jaw_weights > .25):
            candidates = np.flatnonzero(rim & layer)
            y, order = np.unique(face[candidates, 1], return_index=True)
            hi = np.searchsorted(y, stations)
            if np.any(hi == 0) or np.any(hi == len(y)):
                raise ValueError("Kian lip seam does not span the central mouth")
            indices.append(candidates[order[np.stack([hi - 1, hi], axis=-1)]])
            blend.append((stations - y[hi - 1]) / (y[hi] - y[hi - 1]))
        self.ids = np.array(indices) + start
        self.blend = np.array(blend)[..., None]
        self.bodies = bodies
        self.skull = model.body("head").id
        self.weights = weights[:, self.ids.ravel() - start]
        bind = model.skin_bonebindquat[list(bones)][:, [1, 2, 3, 0]]
        inverse = Rotation.from_quat(bind).inv().as_matrix()
        self.local = np.einsum("bij,bvj->bvi", inverse,
                               face[self.ids.ravel() - start] - model.skin_bonebindpos[list(bones), None])

    def interpolate(self, points):
        return points[:, :, 0] * (1 - self.blend) + points[:, :, 1] * self.blend

    def points(self, data):
        """Read the lip rim in head-local metres after forward kinematics."""
        body_rotation = data.xmat[self.bodies].reshape(-1, 3, 3)
        world = np.einsum("bij,bvj->bvi", body_rotation, self.local) + data.xpos[self.bodies, None]
        surface = np.einsum("bv,bvi->vi", self.weights, world)
        surface = (surface - data.xpos[self.skull]) @ data.xmat[self.skull].reshape(3, 3)
        return self.interpolate(surface.reshape(self.ids.shape + (3,)))

    def separation(self, data):
        upper, lower = self.points(data)
        return upper - lower


class LipContact:
    """Preserve a nearly closed source aperture using Kian's jaw and lip slides."""

    def __init__(self, head):
        self.model = head.model
        self.data = mujoco.MjData(self.model)
        self.rim = LipRim(self.model, SIDE_STATIONS)
        self.qpos = [head.jnt_qadr[name] for name in head.names]
        self.controls = [head.act_id[name] for name in ("jaw", *LIP_SLIDES)]
        self.low, self.high = self.model.actuator_ctrlrange[self.controls].T
        # A .01-rad jaw motion and a 1-mm slide each move the seam about 1 mm.
        self.steps = np.r_[.01, np.full(len(LIP_SLIDES), .001)]
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_kinematics(self.model, self.data)
        self.rest_gap = self.rim.separation(self.data)[:, 2]

    def apply(self, targets, source, scale):
        output = targets.copy()
        # Go from full contact preservation below the closure tolerance to the
        # original landmark fit at 2 mm of source aperture. No time filtering.
        blend = np.clip((CONTACT_WINDOW_M - source.max(axis=1)) / (CONTACT_WINDOW_M - CLOSED_GAP_M), 0, 1)
        blend = blend**2 * (3 - 2 * blend)
        for frame in np.flatnonzero(blend):
            pose = targets[frame]
            self.data.qpos[self.qpos] = pose
            mujoco.mj_kinematics(self.model, self.data)
            separation = self.rim.separation(self.data)
            gap = separation[CENTRAL, 2]
            # Allow scan-scale contact uncertainty and never transfer FLAME mesh
            # overlap as a negative target. The neutral seam stays at neutral.
            goal = .00005 + scale * np.maximum(source[frame] - CLOSED_GAP_M, 0)
            change = (goal + np.clip(gap - goal, -.00025, .00025) - gap) * blend[frame]
            if not np.any(change):
                continue
            response = []
            for control, step in zip(self.controls, self.steps):
                index = self.qpos[control]
                self.data.qpos[index] += step
                mujoco.mj_kinematics(self.model, self.data)
                response.append(self.rim.separation(self.data) - separation)
                self.data.qpos[index] -= step
            response = np.array(response)
            # Prefer slides for contact at a nearly closed jaw. The depth term
            # discourages trading vertical separation for front/back separation.
            regularization = .001 * np.diag(np.r_[.50, np.full(len(LIP_SLIDES), .16)])
            design = np.vstack((response[:, CENTRAL, 2].T, .25 * response[:, CENTRAL, 0].T, regularization))
            opening = pose[self.controls]
            low_delta = (self.low - opening) / self.steps
            high_delta = (self.high - opening) / self.steps
            # Keep the correction a local deformation. At the point where the
            # source enters the contact band, it cannot reverse most of a slide's
            # stroke to compensate for a large aperture left by the baseline.
            slide_delta = CONTACT_WINDOW_M * blend[frame] / self.steps[1:]
            low_delta[1:] = np.maximum(low_delta[1:], -slide_delta)
            high_delta[1:] = np.minimum(high_delta[1:], slide_delta)
            # Move the jaw toward neutral by at most about 3 mm at the seam.
            # At/below neutral only the slides can correct the aperture.
            low_delta[0] = -min(max(opening[0], 0) / self.steps[0], 4 * blend[frame])
            high_delta[0] = 0
            free = low_delta < high_delta
            matrix = design[:, free] * 1000
            goal = np.r_[change, np.zeros(len(self.controls) + len(gap))] * 1000
            bounds = (low_delta[free], high_delta[free])
            fit = lsq_linear(matrix, goal, bounds=bounds, method="bvls")
            if not fit.success:
                raise RuntimeError(f"Lip aperture fit failed on frame {frame}: {fit.message}")
            # Near the corners the slides can close the centre while folding the
            # outer rim through itself. Use the shape of the sealed neutral
            # scan as the clearance floor, with room for the linearization error.
            clearance = response[free, :, 2].T * 1000
            minimum = np.minimum(0., (self.rest_gap - separation[:, 2]) * 1000 + .04)
            step = fit.x
            unsafe = clearance @ step < minimum
            if unsafe.any():
                def loss(value):
                    error = matrix @ value - goal
                    return .5 * (error @ error), error @ matrix

                safe = minimize(loss, np.zeros(free.sum()), jac=True, method="SLSQP",
                                bounds=list(zip(*bounds)), constraints=LinearConstraint(clearance, minimum, np.inf),
                                options={"ftol": 1e-9})
                if safe.success and np.all(clearance @ safe.x >= minimum - 1e-7):
                    step = safe.x
                else:
                    # Zero is feasible even when the optimizer stalls at active
                    # actuator bounds. Shorten the proposed correction to the
                    # first contact plane along the feasible segment.
                    step = step * np.min(minimum[unsafe] / (clearance @ step)[unsafe])
            values = opening.copy()
            values[free] += step * self.steps[free]
            output[frame, self.controls] = np.clip(values, self.low, self.high)
        return output
