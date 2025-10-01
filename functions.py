import numpy as np 
import random
import torch

def update_target_network(target_network,online_network,tau):
        target_net_state_dict=target_network.state_dict()
        online_net_state_dict=online_network.state_dict()

        for key in online_net_state_dict:
            target_net_state_dict[key]=(online_net_state_dict[key]*tau+target_net_state_dict[key]*(1-tau))

        target_network.load_state_dict(target_net_state_dict)
            

def set_seed(seed, env):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    env.reset(seed=seed)