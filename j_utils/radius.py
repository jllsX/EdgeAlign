import math

def get_dynamic_radius(current_iter, r_max=50.0, r_min=2.0, gamma=0.001):
    decay_factor = math.exp(-gamma * current_iter)
    current_radius = r_min + (r_max - r_min) * decay_factor
    
    return current_radius
