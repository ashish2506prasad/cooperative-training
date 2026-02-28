from dataclasses import dataclass

import torch

@dataclass
class ConfigModel:
    n_classes: int = 10
    nc: int = 1          
    ncf: int = 48        
    nz: int = 100        
    ngf: int = 48        
    lr_csf: float = 1e-5   
    lr_gen: float = 1e-5   
    num_epochs: int = 100 
    perturbation_bound: float = 1.75 
    print_interval: int = 20  
    csf_T_max: int = 200   
    gen_T_max: int = 2000  
    eta_min: float = 1e-6    
    ce_weight: float = 0                   
    kld_weight: float = .50                   
    grad_weight: float = 0                    
    var_weight: float = 0                     
    perturbation_entropy_weight: float = 0    
    perturbed_kl_div_weight: float = 0        
    pix_weight: float = 0                     
    cosine_sim_weight: float = 0              
    orth_weight: float = 0                    
    use_hooks: bool = None      
    save_images: bool = True    
    image_save_interval: int = 10 
    model_save_path: str = 'mnist_coop_perturbation_stability.pth' 
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    classifier: str = 'resnet18'
    generator: str = 'simple_cnn'
    