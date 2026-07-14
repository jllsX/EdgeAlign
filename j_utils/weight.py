import math

def get_gaussian_weight(current_iter, warmup_iters=1000, lambda_max=1.0):
    if current_iter >= warmup_iters:
        return lambda_max
    
    phase = current_iter / warmup_iters 
    
    return lambda_max * math.exp(-5.0 * (1.0 - phase) ** 2)
