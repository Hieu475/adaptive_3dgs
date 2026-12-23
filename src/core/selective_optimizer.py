"""Selective Adam Optimizer for Adaptive 3D Gaussian Splatting (R21 / Step 12).

Key Features:
1. Selective Parameter Update:
   - Optimizer arithmetic and memory movement scale with O(M) where M is the number of active Gaussians.
   - Only active slices of parameters, first momentum (m), and second momentum (v) are read and written:
       m_t[idx] = β₁ · m_{t-1}[idx] + (1 - β₁) · g_t[idx]
       v_t[idx] = β₂ · v_{t-1}[idx] + (1 - β₂) · (g_t[idx])²
       θ_t[idx] = θ_{t-1}[idx] - (η / (sqrt(v̂_t[idx]) + ε)) · m̂_t[idx]
2. Continuous State Preservation (Zero-Reset Densification):
   - When new Gaussians are added during densification, `extend_state(n_new)` extends state buffers
     without destroying existing historical momentum and variance.
3. State Compaction:
   - `prune_state(keep_mask)` compacts state tensors when low-value Gaussians are pruned.
"""
import torch
from typing import List, Dict, Optional, Tuple, Any


def _adam_slice(g, m, v, steps, lr: float, beta1: float, beta2: float, eps: float):
    """Elementwise Adam update on gathered slices; returns (new_m, new_v, delta). Fusable."""
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)
    step_f = steps.to(g.dtype)
    while step_f.ndim < g.ndim:
        step_f = step_f.unsqueeze(-1)
    bc1 = 1.0 - beta1 ** step_f
    bc2 = 1.0 - beta2 ** step_f
    delta = (lr / bc1) * (m / (torch.sqrt(v) / torch.sqrt(bc2) + eps))
    return m, v, delta


_FUSED = {"fn": None, "tried": False}


def _get_adam_fn(use_compile: bool):
    if not use_compile:
        return _adam_slice
    if not _FUSED["tried"]:
        _FUSED["tried"] = True
        try:
            _FUSED["fn"] = torch.compile(_adam_slice, dynamic=True)
        except Exception:
            _FUSED["fn"] = None
    return _FUSED["fn"] or _adam_slice


class SelectiveAdam:
    """Selective Adam optimizer that updates only active parameter slices."""
    
    def __init__(
        self,
        param_groups: List[Dict[str, Any]],
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        fused: bool = False,
    ):
        self.cons_beta = 0.0   # consolidation strength: lr_i /= 1 + beta * importance_i (dense path only)
        self.cons_decay = 1.0  # per-frame decay of accumulated importance
        self.lr_scale = 1.0  # multiplies every group's lr (set per micro-step by the caller)
        self.fused = fused  # torch.compile the elementwise update (fewer kernel launches)
        self.masked = False  # set by the pipeline (training.adam_masked): masked dense update instead of gather/scatter
        self.param_groups = param_groups
        self.betas = betas
        self.eps = eps
        self.state: Dict[torch.nn.Parameter, Dict[str, torch.Tensor]] = {}
        
        # Initialize state for all parameters
        for group in self.param_groups:
            for p in group['params']:
                self._init_param_state(p)

    def _init_param_state(self, p: torch.nn.Parameter):
        """Initialize zero momentum and step counts for parameter p."""
        if p not in self.state:
            N = p.shape[0] if p.ndim > 0 else 0
            dev = p.device
            self.state[p] = {
                'step': torch.zeros(N, dtype=torch.long, device=dev),
                'exp_avg': torch.zeros_like(p.data),
                'exp_avg_sq': torch.zeros_like(p.data),
                'omega': torch.zeros_like(p.data),   # accumulated squared gradient (importance for earlier views)
                'facc': torch.zeros_like(p.data),    # squared-gradient sum within the current frame
                'fn': 0,
            }

    def zero_grad(self):
        """Zero gradients for all parameters."""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.grad.detach_()
                    p.grad.zero_()

    @torch.no_grad()
    def step(self, mask: Optional[torch.Tensor] = None, active_idx: Optional[torch.Tensor] = None,
             dense: bool = False):
        """Perform selective Adam update step on active indices only.
        
        Args:
            mask: (N,) boolean tensor of active Gaussians, OR
            active_idx: (M,) 1D tensor of active Gaussian indices.
        """
        beta1, beta2 = self.betas
        act_mask = None
        if self.masked and active_idx is not None and not dense:
            act_mask = {}   # per-length boolean masks, built once per step

        for group in self.param_groups:
            lr = group.get('lr', 1e-3) * self.lr_scale
            
            for p in group['params']:
                if p.grad is None or p.numel() == 0:
                    continue
                    
                N = p.shape[0]
                if p not in self.state or self.state[p]['exp_avg'].shape[0] != N:
                    self._init_param_state(p)
                    
                state = self.state[p]

                if dense:
                    # All Gaussians active: in-place update, no gather/scatter.
                    g = p.grad
                    m, v, steps = state['exp_avg'], state['exp_avg_sq'], state['step']
                    steps += 1
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    step_f = steps.to(g.dtype)
                    while step_f.ndim < g.ndim:
                        step_f = step_f.unsqueeze(-1)
                    bc1 = 1.0 - beta1 ** step_f
                    bc2 = 1.0 - beta2 ** step_f
                    upd = (1.0 / bc1) * (m / (torch.sqrt(v) / torch.sqrt(bc2) + self.eps))
                    if self.cons_beta > 0.0:
                        om = state['omega']
                        upd = upd / (1.0 + self.cons_beta * om / (om.mean() + 1e-30))
                        state['facc'].addcmul_(g, g)
                        state['fn'] += 1
                    p.data.sub_(lr * upd)
                    continue
                
                if act_mask is not None:
                    # masked dense update: same result as the gather/scatter path below (inactive rows keep m, v, step
                    # and their value) without the index kernels; cheaper when most rows are active
                    if N not in act_mask:
                        mk = torch.zeros(N, dtype=torch.bool, device=p.device)
                        mk[active_idx[active_idx < N]] = True
                        act_mask[N] = mk
                    mk = act_mask[N]
                    mb = mk.view(-1, *([1] * (p.ndim - 1)))
                    steps = state['step'] + mk.to(state['step'].dtype)
                    m_new, v_new, delta = _adam_slice(p.grad, state['exp_avg'], state['exp_avg_sq'], steps.clamp(min=1), float(lr), beta1, beta2, self.eps)
                    state['exp_avg'] = torch.where(mb, m_new, state['exp_avg'])
                    state['exp_avg_sq'] = torch.where(mb, v_new, state['exp_avg_sq'])
                    state['step'] = steps
                    p.data.sub_(torch.where(mb, delta, torch.zeros_like(delta)))
                    continue

                # Resolve active indices
                if active_idx is not None:
                    indices = active_idx[active_idx < N]
                elif mask is not None:
                    indices = torch.where(mask[:N])[0]
                else:
                    indices = torch.arange(N, device=p.device)
                    
                if len(indices) == 0:
                    continue
                    
                # Extract active gradient slice (M, ...)
                g = p.grad[indices]
                
                # Extract active momentum and variance slices
                m = state['exp_avg'][indices]
                v = state['exp_avg_sq'][indices]
                steps = state['step'][indices] + 1
                state['step'][indices] = steps
                fn = _get_adam_fn(self.fused)
                m_new, v_new, delta = fn(g, m, v, steps, float(lr), beta1, beta2, self.eps)
                state['exp_avg'][indices] = m_new
                state['exp_avg_sq'][indices] = v_new
                p.data[indices] -= delta

    @torch.no_grad()
    def end_frame(self):
        """Fold the squared gradients of the frame just optimized into the importance of every Gaussian."""
        if self.cons_beta <= 0.0:
            return
        for group in self.param_groups:
            for p in group['params']:
                st = self.state.get(p)
                if st is None or st['fn'] == 0 or st['facc'].shape != st['omega'].shape:
                    if st is not None:
                        st['facc'] = torch.zeros_like(st['omega']); st['fn'] = 0
                    continue
                st['omega'].mul_(self.cons_decay).add_(st['facc'] / st['fn'])
                st['facc'].zero_(); st['fn'] = 0

    def extend_state(self, n_new: int, device: Optional[torch.device] = None):
        """Extend optimizer momentum and variance state for n_new added Gaussians without reset."""
        if n_new <= 0:
            return
            
        for group in self.param_groups:
            for p in group['params']:
                N_curr = p.shape[0]
                dev = device or p.device
                
                if p not in self.state:
                    self._init_param_state(p)
                    continue
                    
                state = self.state[p]
                old_len = state['step'].shape[0]
                
                if old_len < N_curr:
                    diff = N_curr - old_len
                    # Extend step counter with zeros
                    state['step'] = torch.cat([
                        state['step'],
                        torch.zeros(diff, dtype=torch.long, device=dev)
                    ], dim=0)
                    
                    # Extend exp_avg
                    extra_shape = (diff,) + p.shape[1:]
                    state['exp_avg'] = torch.cat([
                        state['exp_avg'],
                        torch.zeros(extra_shape, dtype=p.dtype, device=dev)
                    ], dim=0)
                    
                    # Extend exp_avg_sq
                    state['exp_avg_sq'] = torch.cat([
                        state['exp_avg_sq'],
                        torch.zeros(extra_shape, dtype=p.dtype, device=dev)
                    ], dim=0)
                    for k in ('omega', 'facc'):
                        state[k] = torch.cat([state[k], torch.zeros(extra_shape, dtype=p.dtype, device=dev)], dim=0)

    def prune_state(self, keep_mask: torch.Tensor):
        """Prune state buffers to match pruned parameter tensors."""
        for group in self.param_groups:
            for p in group['params']:
                if p in self.state:
                    state = self.state[p]
                    k_mask = keep_mask[:state['step'].shape[0]].to(p.device)
                    state['step'] = state['step'][k_mask]
                    state['exp_avg'] = state['exp_avg'][k_mask]
                    state['exp_avg_sq'] = state['exp_avg_sq'][k_mask]
                    state['omega'] = state['omega'][k_mask]
                    state['facc'] = state['facc'][k_mask]

    def state_dict(self) -> Dict[str, Any]:
        """Return state dictionary of the optimizer."""
        param_states = {}
        for p, s in self.state.items():
            param_states[id(p)] = {
                'step': s['step'].clone(),
                'exp_avg': s['exp_avg'].clone(),
                'exp_avg_sq': s['exp_avg_sq'].clone(),
            }
        return {
            'state': param_states,
            'param_groups': self.param_groups,
            'betas': self.betas,
            'eps': self.eps,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Load optimizer state from dictionary."""
        self.param_groups = state_dict.get('param_groups', self.param_groups)
        self.betas = state_dict.get('betas', self.betas)
        self.eps = state_dict.get('eps', self.eps)
        
        saved_states = state_dict.get('state', {})
        for group in self.param_groups:
            for p in group['params']:
                p_id = id(p)
                if p_id in saved_states:
                    self.state[p] = {
                        'step': saved_states[p_id]['step'].clone().to(p.device),
                        'exp_avg': saved_states[p_id]['exp_avg'].clone().to(p.device),
                        'exp_avg_sq': saved_states[p_id]['exp_avg_sq'].clone().to(p.device),
                    }

