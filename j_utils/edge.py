import torch

def compute_uncertainty_mask(
        logits: torch.Tensor,
        tau_low: float,
        tau_high: float,
    ) -> torch.Tensor:
        assert logits.dim() == 4, "logits 必须为 (B, C, H, W)"
        probs = torch.softmax(logits, dim=1)
        p_max = probs.max(dim=1)[0]                     
        return (p_max >= tau_low) & (p_max <= tau_high)

def extract_semantic_edges(
        logits: torch.Tensor,
        uncert_mask = None,
    ) -> torch.Tensor:
        assert logits.dim() == 4, "logits 必须为 (B, C, H, W)"
        B, C, H, W = logits.shape

        seg = torch.argmax(torch.softmax(logits, dim=1), dim=1)  

        edge = torch.zeros((B, H, W), dtype=torch.bool, device=logits.device)
        if H > 1:
            edge[:, :-1, :] = (seg[:, :-1, :] != seg[:, 1:, :])
        if W > 1:
            edge[:, :, :-1] |= (seg[:, :, :-1] != seg[:, :, 1:])

        if uncert_mask is not None:
            assert uncert_mask.shape == (B, H, W), "uncert_mask 形状必须匹配 (B, H, W)"
            edge = edge & uncert_mask

        return edge.unsqueeze(1).float()

def extract_depth_edges(
        depth: torch.Tensor,
        uncert_mask = None,
        tau_depth: float = 0.05,
    ) -> torch.Tensor:
        assert depth.dim() == 4 and depth.shape[1] == 1, "depth 必须为 (B, 1, H, W)"
        B, _, H, W = depth.shape

        grad_y = torch.zeros_like(depth)
        if H > 1:
            grad_y[:, :, :-1, :] = depth[:, :, 1:, :] - depth[:, :, :-1, :]

        grad_x = torch.zeros_like(depth)
        if W > 1:
            grad_x[:, :, :, :-1] = depth[:, :, :, 1:] - depth[:, :, :, :-1]

        grad_mag = torch.sqrt(grad_x**2 + grad_y**2)
        edge = (grad_mag > tau_depth)                   

        if uncert_mask is not None:
            assert uncert_mask.shape == (B, H, W), "uncert_mask 形状必须匹配 (B, H, W)"
            edge = edge.squeeze(1) & uncert_mask
            edge = edge.unsqueeze(1)

        return edge.float()