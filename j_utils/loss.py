import torch
import torch.nn as nn
import torch.nn.functional as F

def alignment_loss(P_star, P, reduction='mean', eps=1e-8):
    log_P = torch.log(P + eps)                    
    
    kl_per_pixel = torch.sum(P_star * (torch.log(P_star + eps) - log_P), dim=1)  
    
    if reduction == 'mean':
        loss = kl_per_pixel.mean()                
    else:
        loss = kl_per_pixel.sum()
    
    return loss

def alignment_loss_kl(P_star_logits, P_logits, temperature=1.0,
                       reduction='mean' #'batchmean'
                       ):

    log_P = F.log_softmax(P_logits / temperature, dim=1)      
    soft_P_star = F.softmax(P_star_logits / temperature, dim=1)  
    
    loss = F.kl_div(log_P, soft_P_star, reduction=reduction) * 21
    
    if temperature != 1.0:
        loss = loss * (temperature ** 2)

    return loss

def alignment_loss_kl_coco(P_star_logits, P_logits, temperature=1.0,
                       reduction='mean' #'batchmean'
                       ):

    log_P = F.log_softmax(P_logits / temperature, dim=1)      
    soft_P_star = F.softmax(P_star_logits / temperature, dim=1) 
    
    loss = F.kl_div(log_P, soft_P_star, reduction=reduction) * 81
    
    if temperature != 1.0:
        loss = loss * (temperature ** 2)
    
    return loss

class Difference_Regularization_Learning_loss(nn.Module):
    def __init__(self,
                 kernel_size = 3,
                 feature_distance_metric='CS',
                 high_weight = 1,
                 low_weight = 1,
                 depth_diff_thresh_high = 0.8, 
                 depth_diff_thresh_low = 0.2, 
                 depth_gamma = 2.0,                 
                 ):
        super(Difference_Regularization_Learning_loss, self).__init__()
        self.kernel_size = kernel_size  
        self.padding = kernel_size // 2 
        self.feature_distance_metric = feature_distance_metric
        self.high_weight = high_weight 
        self.low_weight = low_weight 
        self.depth_diff_thresh_high = depth_diff_thresh_high
        self.depth_diff_thresh_low = depth_diff_thresh_low
        self.depth_gamma = depth_gamma 

    def forward(self, feature, depth, prediction):
        assert feature.dim() == 4 and depth.dim() == 4 and prediction.dim() == 4, "Input tensors must be 4D (B, C, H, W)"
        assert depth.size(1) == 1, "Depth map must have a single channel" 
        assert prediction.size(1) == 21 or prediction.size(1) == 81, "prediction map must have 21 or 81 channels" 

        B, C, H, W = feature.size()  
  
        feature_unfold = F.unfold(feature, kernel_size=self.kernel_size, padding=self.padding)  
        feature_unfold = feature_unfold.view(B, C, self.kernel_size * self.kernel_size, H, W)  
        feature_center = feature.unsqueeze(2)  

        if self.feature_distance_metric == 'ED':
            feature_diff = feature_unfold - feature_center  
            squared_l2_dist = (feature_diff ** 2).sum(dim=1, keepdim=True)  
            sigma_f_squared = squared_l2_dist.mean(dim=(2, 3, 4), keepdim=True) + 1e-8
            feature_diff_norm = 1.0 - torch.exp(-squared_l2_dist / (2.0 * sigma_f_squared))
        elif self.feature_distance_metric == 'CS': 
            cosine_sim = F.cosine_similarity(feature_unfold, feature_center, dim=1, eps=1e-8)
            cosine_sim = cosine_sim.unsqueeze(1) 
            feature_diff_norm = (1.0 - cosine_sim) / 2.0
        
        prediction = F.softmax(prediction, dim=1).detach() 
        prediction_confidence, prediction_seg = torch.max(prediction, dim=1) 
        prediction_padded = F.pad(prediction_seg.unsqueeze(1), pad=(self.padding, self.padding, self.padding, self.padding), mode='replicate') 
        prediction_unfold = F.unfold(prediction_padded.float(), kernel_size=self.kernel_size, padding=0)  
        prediction_unfold = prediction_unfold.view(B, 1, self.kernel_size * self.kernel_size, H, W)  
        prediction_center = prediction_seg.unsqueeze(1).unsqueeze(2)  
        prediction_diff = prediction_unfold - prediction_center  
        point_pair = (prediction_diff != 0) 
        
        depth_padded = F.pad(depth, pad=(self.padding, self.padding, self.padding, self.padding), mode='replicate') 
        depth_unfold = F.unfold(depth_padded, kernel_size=self.kernel_size, padding=0)  
        depth_unfold = depth_unfold.view(B, 1, self.kernel_size * self.kernel_size, H, W)  
        depth_center = depth.unsqueeze(2)  
        depth_diff = torch.abs(depth_unfold - depth_center)  

        sigma_d = depth_diff.mean(dim=(2, 3, 4), keepdim=True) + 1e-5
        sigma_d = sigma_d * self.depth_gamma 
        depth_diff_normalized = 1.0 - torch.exp(-(depth_diff ** 2) / (2.0 * (sigma_d ** 2)))

        depth_diff_mask_high = depth_diff_normalized > self.depth_diff_thresh_high  
        depth_diff_mask_low = depth_diff_normalized < self.depth_diff_thresh_low   

        depth_diff_mask_high_float = (depth_diff_mask_high * point_pair).float()
        depth_diff_mask_low_float = (depth_diff_mask_low * point_pair).float()    

        mse_high = F.mse_loss(
            feature_diff_norm[depth_diff_mask_high_float.bool()],
            depth_diff_normalized[depth_diff_mask_high_float.bool()],
            reduction='mean'
        ) if depth_diff_mask_high_float.sum() > 0 else torch.tensor(0.0).to(feature.device)
        mse_low = F.mse_loss(
            feature_diff_norm[depth_diff_mask_low_float.bool()],
            depth_diff_normalized[depth_diff_mask_low_float.bool()],
            reduction='mean'
        ) if depth_diff_mask_low_float.sum() > 0 else torch.tensor(0.0).to(feature.device)

        loss = self.high_weight * mse_high + self.low_weight * mse_low

        return loss