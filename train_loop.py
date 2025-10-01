import gymnasium as gym
import torch.optim as optim
import torch
import torch.nn.functional as F
import numpy as np
from DDPG_networks import ActorNetwork,CriticNetwork
from DDPG_BUFFER import ReplayBuffer
from functions import update_target_network,set_seed


env = gym.make("Pendulum-v1")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
space_size=env.observation_space.shape[0]
action_size=env.action_space.shape[0]
hidden_size_actor=128
hidden_size_critic=256
episodes=500
D=10000
gamma=0.9165756800641024
batch_size=512
tau=0.04498369096574398
sigma=0.2
max_action=2
lr_a=0.0008862872725453986
lr_c=0.0005821430422175314
s=23
set_seed(s,env)



actor_online,actor_target=ActorNetwork(space_size,hidden_size_actor).to(device),ActorNetwork(space_size,hidden_size_actor).to(device)
actor_online_optim=optim.Adam(actor_online.parameters(),lr=lr_a)
actor_target.load_state_dict(actor_online.state_dict())
critic_online,critic_target=CriticNetwork(space_size,hidden_size_critic,action_size).to(device),CriticNetwork(space_size,hidden_size_critic,action_size).to(device)
critic_online_optim=optim.Adam(critic_online.parameters(),lr=lr_c)
critic_target.load_state_dict(critic_online.state_dict())
replay_buffer=ReplayBuffer(D)
episode_reward=[]
losses=[]

if not hasattr(np, "bool8"):
        np.bool8 = np.bool_
        
for episode in range(episodes):
        
    done=False
    state,info=env.reset()
    total_reward=0
    step=0
    actor_losses=[]
    critic_losses=[]

    while not done:
            step+=1
            noise=torch.normal(mean=0,std=sigma*2,size=(action_size,),device=device)
            #calculo las acciones con la red actor principal
            action_det=actor_online(torch.tensor(state,dtype=torch.float32,device=device))
            action=action_det+noise
            action=action*max_action
            action=torch.clamp(action,-2,2)

            next_state,reward,terminated,truncated,_=env.step(action.detach().cpu().numpy())
            done=terminated or truncated
            replay_buffer.push(state,action,reward,next_state,done)

            if len(replay_buffer)>=batch_size:
                states,actions,rewards,next_states,dones=replay_buffer.sample(batch_size)

                #calculamos todos los targets con las redes target

                a_target=actor_target(next_states)
                q_target=critic_target(next_states,a_target).squeeze()
                td_target=rewards+q_target*gamma*(1-dones.float())

                #actualizamos el critic principal
                value=critic_online(states,actions).squeeze()
                critic_loss=F.mse_loss(td_target.detach(),value)
                critic_online_optim.zero_grad()
                critic_loss.backward()
                critic_online_optim.step()

                #actualizamos el actor principal

                a_online=actor_online(states)
                q_online=critic_online(states,a_online)

                actor_loss=-(q_online).mean()
                actor_online_optim.zero_grad()
                actor_loss.backward()
                actor_online_optim.step()

                actor_losses.append(actor_loss)
                critic_losses.append(critic_loss)

                
                
                #actualizamos las redes target
                update_target_network(actor_target,actor_online,tau)
                update_target_network(critic_target,critic_online,tau)

            total_reward+=reward
            state=next_state
            
            
            sigma=max(0.1,0.3*(0.99**episode))

            actor_loss= torch.stack(actor_losses).mean() if actor_losses else torch.tensor(0.0)
            critic_loss = torch.stack(critic_losses).mean() if critic_losses else torch.tensor(0.0)
            loss= actor_loss + critic_loss
            losses.append(loss.item()) if loss else torch.tensor(0.0)



        
    episode_reward.append(total_reward)
    print(f"Episode {episode+1}, Reward: {total_reward:.2f}, Actor Loss: {actor_loss.item():.4f}, Critic Loss: {critic_loss.item():.4f}, Total Loss: {loss.item(): .4f}, step:{step}, device: {device}")