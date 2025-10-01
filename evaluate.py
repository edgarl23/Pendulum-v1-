import torch
import gymnasium as gym
import numpy as np


rewards = []
max_action = 2.0  # en Pendulum = 2.0
env = gym.make("Pendulum-v1",render_mode="human")
pruebas=50
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for ep in range(pruebas):
        state, _ = env.reset()  # cambiamos semilla en cada episodio
        done = False
        total_reward = 0

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device)

            # Actor prediccion
            with torch.no_grad():
                action = actor_online(state_tensor).cpu().numpy().flatten() #red principal del actor
            
            # Escalar acción  
            action = np.clip(action * max_action, -max_action, max_action)

            # Ejecutar acción en el entorno
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            total_reward += reward
            state = next_state

        rewards.append(total_reward)
        print(f" Episodio {ep+1} → Recompensa total: {total_reward:.2f}")

avg_reward = np.mean(rewards)
print(f"\nRecompensa promedio en {pruebas} episodios: {avg_reward:.2f}")
env.close()