
import optuna
from optuna.pruners import MedianPruner
import gymnasium as gym
import torch
import torch.optim as optim
import torch.nn.functional as F
from DDPG_networks import ActorNetwork,CriticNetwork
from DDPG_BUFFER import ReplayBuffer
import numpy as np
from functions import update_target_network



def objective(trial):
    
    env = gym.make("Pendulum-v1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    space_size=env.observation_space.shape[0]
    action_size=env.action_space.shape[0]

    #Hiperparametros que se van a 
    

    hidden_size_actor=trial.suggest_categorical("hidden_size_actor", [64, 128, 256])
    hidden_size_critic=trial.suggest_categorical("hidden_size_critic", [64, 128, 256])
    lr_a=trial.suggest_float("lr_actor", 1e-5, 1e-3,log=True)
    lr_c=trial.suggest_float("lr_critic", 1e-5, 1e-3,log=True)
    
    D=trial.suggest_categorical("buffer_size", [10_000, 20_000, 30_000,  40_000,50_000])
    gamma=trial.suggest_uniform("gamma", 0.90, 0.999)
    batch_size=trial.suggest_categorical("batch_size", [64, 128, 256, 512])
    tau=trial.suggest_float("tau", 1e-3, 1e-1, log=True)
    sigma=0.2
    max_action=2

    episodes=50
    episode_reward=[]
    losses=[]

    actor_online,actor_target=ActorNetwork(space_size,hidden_size_actor).to(device),ActorNetwork(space_size,hidden_size_actor).to(device)
    actor_online_optim=optim.Adam(actor_online.parameters(),lr=lr_a)
    actor_target.load_state_dict(actor_online.state_dict())
    critic_online,critic_target=CriticNetwork(space_size,hidden_size_critic,action_size).to(device),CriticNetwork(space_size,hidden_size_critic,action_size).to(device)
    critic_online_optim=optim.Adam(critic_online.parameters(),lr=lr_c)
    critic_target.load_state_dict(critic_online.state_dict())
    replay_buffer=ReplayBuffer(D)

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
                #calculo las acciones con la red actor principal
                noise=torch.normal(mean=0,std=sigma*2,size=(action_size,),device=device)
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
            trial.report(np.mean(episode_reward[-10:]), episode)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return np.mean(episode_reward[-10:])





# Ejecutar Optuna

study = optuna.create_study(direction="maximize",pruner=MedianPruner(n_startup_trials=5,n_warmup_steps=10))
study.optimize(objective, n_trials=100)  # pruebas

print("Mejores hiperparámetros:", study.best_params)
print("Mejor valor:", study.best_value)