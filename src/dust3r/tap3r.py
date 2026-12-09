"""TAP3R inference, extracted from the original two-state experiment runner.

The recurrent step comes from bench_sys.Runner / bench_dense.RunnerD;
fast_rate and pose_only come from bench_2s; power_floor and solve_bias come
from rate_control; OnlineFuser and the SO(3) functions come from dual_state
and fusion. The experiment-specific dataset, logging, benchmark and Slurm
code has been removed. The frozen TTT3R backbone is used as-is.
"""

import sys
import numpy as np
import torch

from dust3r.utils.camera import camera_to_pose_encoding
from dust3r.utils.geometry import geotrf


def power_floor(r0, t0, b, r_min):
    return lambda t: max(r_min, r0 * (1.0 + t / t0) ** (-b))

def solve_bias(logits, rate, iters=60):
    """Scalar b with mean(sigmoid(logits + b)) = rate, by bisection without host syncs."""
    a = logits.double()
    lo = torch.tensor(-60.0, dtype=torch.float64, device=a.device)
    hi = torch.tensor(60.0, dtype=torch.float64, device=a.device)
    target = torch.tensor(float(rate), dtype=torch.float64, device=a.device)
    for _ in range(iters):
        mid = (lo + hi) / 2
        above = torch.sigmoid(a + mid).mean() > target
        hi = torch.where(above, mid, hi); lo = torch.where(above, lo, mid)
    return (lo + hi) / 2

DSTAR = power_floor(r0=0.17, t0=100.0, b=0.75, r_min=0.01)
KG = dict(r=0.3, g=1.0, lo=0.01, hi=0.95)
ALPHA, SCALE, GATE = 0.2, "unit", 30.0


def pose_only(model, dec):
    """= the pose branch of the DPT head (dpt_head.py: pose_head(x[-1][:, 0]) + postprocess_pose), without the dense heads."""
    H = model.downstream_head; DH = sys.modules[type(H).__module__]          # model.head = transpose_to_landscape wrapper
    with torch.amp.autocast('cuda', enabled=False):
        pose = H.pose_head(dec[model.dec_depth].float()[:, 0].clone())
    return DH.postprocess_pose(pose, H.pose_mode)

def fast_rate(kind, i, new_st, st, attn):
    """Write rate [b, nstate, 1] of the fast state (row 0 of a batch)."""
    if i == 0 or kind == 'C': return torch.ones_like(new_st[..., :1])
    if kind == 'T':                                              # = official ttt3r branch: sigmoid(mean over layers, heads, image keys)
        logit = torch.stack([a[0:1] for a in attn], 0).mean(dim=(0, 2, 4))      # [1, nstate]
        return torch.sigmoid(logit)[..., None]
    if kind == 'O':
        e = (new_st - st).float().norm(dim=-1, keepdim=True); ebar = e.mean(dim=1, keepdim=True).clamp_min(1e-12)
        return (KG['r'] * (e / ebar) ** KG['g']).clamp(KG['lo'], KG['hi']).to(new_st.dtype)
    if kind == 'S': return torch.full_like(new_st[..., :1], DSTAR(i))
    raise ValueError(kind)

def to_c2w(enc):
    from dust3r.utils.camera import pose_encoding_to_camera
    return pose_encoding_to_camera(torch.cat([p.reshape(1, -1) for p in enc]), pose_encoding_type='absT_quaR').numpy().astype(np.float64)

def anneal_gate(logits, t):
    """The experiment's mean-matched schedule plug-in; logits are state-token logits."""
    if t == 0:
        return torch.ones_like(logits)
    return torch.sigmoid(logits.double() + solve_bias(logits, DSTAR(t))).to(logits.dtype)


def ang(Rm):
    return np.degrees(np.arccos(np.clip((np.trace(Rm, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))

def so3_log(Rm):          # batch, angles < 180 deg (callers gate large ones)
    th = np.arccos(np.clip((np.trace(Rm, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    w = np.stack([Rm[..., 2, 1] - Rm[..., 1, 2], Rm[..., 0, 2] - Rm[..., 2, 0], Rm[..., 1, 0] - Rm[..., 0, 1]], -1)
    k = np.where(th > 1e-8, th / (2 * np.sin(np.maximum(th, 1e-8))), 0.5)
    return w * k[..., None]

def so3_exp(v):
    th = np.linalg.norm(v, axis=-1, keepdims=True); a = v / np.maximum(th, 1e-12); th = th[..., None]
    K = np.zeros(v.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -a[..., 2], a[..., 1], -a[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

class OnlineFuser:
    """Per-frame form of fusion_20261017.fuse(F, S, [ALPHA], SCALE) (same arithmetic, one alpha)."""

    def __init__(self, alpha=ALPHA, scale=SCALE, gate=GATE):
        assert scale == 'unit'
        self.alpha, self.gate = alpha, gate
        self.prev_f = self.x = None

    @staticmethod
    def _orth(P):
        P = P.astype(np.float64).copy()
        u, _, vt = np.linalg.svd(P[:3, :3])
        if np.linalg.det(u @ vt) < 0: vt[-1, :] *= -1
        P[:3, :3] = u @ vt
        return P

    def step(self, f, s):
        f, s = self._orth(f), self._orth(s)
        if self.x is None:
            self.prev_f, self.x = f, s.copy()
            return self.x.copy()
        p = self.x @ (np.linalg.inv(self.prev_f) @ f)
        rc = p[:3, :3].T @ s[:3, :3]
        a = self.alpha if ang(rc) <= self.gate else 0.0
        p[:3, :3] = p[:3, :3] @ so3_exp(a * so3_log(rc[None]))[0]
        p[:3, 3] = (1 - a) * p[:3, 3] + a * s[:3, 3]
        self.prev_f, self.x = f, p
        return p.copy()

def fuse_online(F, S):
    fu = OnlineFuser()
    return np.stack([fu.step(f, s) for f, s in zip(F, S)])

class TAP3R:
    """The existing serial two-state runner (O/S), emitting one frame at a time.

    The input resolution stays fixed for a stream. Fast state uses the pose
    head only; slow state provides pose and full-resolution pointmaps.
    """

    def __init__(self, model, H, W, pose_only=False, dev=None):
        if not model.pose_head_flag:
            raise ValueError('TAP3R requires a CUT3R model with a pose head')
        self.m = model.eval()
        self.kinds = ('O', 'S')
        self.heads = ('pose', 'pose' if pose_only else 'full')
        self.HW = (H, W)
        self.dev = torch.device(dev) if dev is not None else next(model.parameters()).device
        self.img = torch.empty(1, 3, H, W, device=self.dev)
        self.ts = torch.tensor([[H, W]], device=self.dev)
        self.rS = None
        self.i = 0
        self.fuser = OnlineFuser()

    def encode(self):
        out, pos = self.m._encode_image(self.img, self.ts)[:2]
        return out[-1], pos

    def branch(self, k, feat, pos, g, first):
        m = self.m; kind = self.kinds[k] if k == 0 else 'S'
        pose_feat = m.pose_token.expand(1, -1, -1) if first else m.pose_retriever.inquire(g, self.mem[k])
        pose_pos = -torch.ones(1, 1, 2, device=self.dev, dtype=pos.dtype)
        new_st, dec, _, cross, _, _ = m._recurrent_rollout(self.st[k], self.state_pos, feat, pos, pose_feat, pose_pos, self.init_state,
                                                           img_mask=None, reset_mask=None, update=None, return_attn=(kind == 'T'))
        new_mem = m.pose_retriever.update_mem(self.mem[k], g, dec[-1][:, 0:1])
        if self.heads[k] == 'pose':
            cam = pose_only(m, dec)
        else:
            hi = [dec[0].float(), dec[m.dec_depth * 2 // 4][:, 1:].float(), dec[m.dec_depth * 3 // 4][:, 1:].float(), dec[m.dec_depth].float()]
            self.result = m.downstream_head(hi, self.HW, pos=pos)
            cam = self.result["camera_pose"]
        if first: r = torch.ones_like(new_st[..., :1])
        elif kind == 'S': r = self.rS                                          # = torch.full_like(.., D*(i)), filled per frame
        else: r = fast_rate(kind, 1, new_st, self.st[k], cross)
        self.st[k].copy_(new_st * r + self.st[k] * (1 - r)); self.mem[k].copy_(new_mem); self.cam[k].copy_(cam)

    def frame(self, first=False):
        feat, pos = self.encode(); g = self.m._get_img_level_feat(feat)
        if first:
            st0, self.state_pos = self.m._init_state(feat, pos); self.init_state = st0.clone()
            mem0 = self.m.pose_retriever.mem.expand(1, -1, -1)
            self.st = [st0.clone() for _ in self.kinds]; self.mem = [mem0.clone() for _ in self.kinds]
            self.cam = [torch.empty(1, 7, device=self.dev) for _ in self.kinds]
            self.rS = torch.empty_like(st0[..., :1])
        for k in range(len(self.kinds)): self.branch(k, feat, pos, g, first)

    @torch.no_grad()
    def step(self, image):
        """Execute the original eager serial runner step and fuse its outputs."""
        if tuple(image.shape) != (1, 3, *self.HW):
            raise ValueError('Expected one RGB frame at the stream resolution')
        with torch.autocast(device_type=self.dev.type, enabled=False):
            # The frame loop from bench_sys.Runner.run, without benchmark buffers.
            self.img.copy_(image, non_blocking=True)
            if self.rS is not None and self.i > 0: self.rS.fill_(DSTAR(self.i))
            self.frame(first=(self.i == 0))
            self.i += 1
            F, S = to_c2w([c.cpu() for c in self.cam])
            fused = torch.from_numpy(self.fuser.step(F, S))[None]
            result = dict(self.result) if self.heads[1] == 'full' else {}
            result['camera_pose'] = camera_to_pose_encoding(fused).to(self.img)
            result['camera_to_world'] = fused.to(self.dev)
            result['fast_camera_pose'] = self.cam[0].clone()
            result['slow_camera_pose'] = self.cam[1].clone()
            if self.heads[1] == 'full':
                # recon_smoke.py: fused camera pose composed with slow local points.
                points = result['pts3d_in_self_view']
                result['pts3d_in_other_view'] = geotrf(fused.to(points), points)
                result['conf'] = result['conf_self']
            return result


def forward_tap3r(model, views, device, ret_state=False, keep_on_device=False):
    """Adapt the extracted runner to TTT3R's existing inference entry points."""
    runner = None
    predictions = []
    for view in views:
        def flag(key, default, reduction):
            value = view.get(key)
            return default if value is None else bool(reduction(torch.as_tensor(value)))
        if (not flag('img_mask', True, torch.all) or flag('ray_mask', False, torch.any)
                or flag('reset', False, torch.any) or not flag('update', True, torch.all)):
            raise ValueError('TAP3R expects RGB frames with updates enabled and no resets')
        image = view['img']
        if runner is None:
            runner = TAP3R(model, *image.shape[-2:], dev=device)
        result = runner.step(image)
        predictions.append(result if keep_on_device else {k: v.cpu() for k, v in result.items()})
    if ret_state:
        # Only the last slow state is returned; the legacy viewer accepts this tuple.
        states = [] if runner is None else [(runner.st[1], runner.state_pos,
                    runner.init_state, runner.mem[1], model.pose_retriever.mem.expand(1, -1, -1))]
        return predictions, views, states
    return predictions, views
