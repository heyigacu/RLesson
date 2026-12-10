import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

torch.manual_seed(42)
torch.set_num_threads(1)

class Maze:
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    walls = {(1, 1), (2, 1)}

    def encode(self):
        x, y = self.pos
        return F.one_hot(torch.tensor(x * 4 + y), 16).float()

    def reset(self):
        self.pos = (0, 0)
        return self.encode()

    def step(self, action):
        x, y = self.pos
        dx, dy = self.actions[action]
        nx, ny = x + dx, y + dy
        if not (0 <= nx < 4 and 0 <= ny < 4) or (nx, ny) in self.walls:
            return self.encode(), -10, False
        self.pos = (nx, ny)
        done = self.pos == (3, 3)
        return self.encode(), 100 if done else -1, done


def main():
    env = Maze()
    model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 4))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    gamma = 0.95

    history, lengths = [], []
    # Training: REINFORCE
    for epoch in range(3000):
        state = env.reset()
        log_probs, rewards = [], []
        for t in range(100):
            dist = Categorical(logits=model(state))
            action = dist.sample()
            state, reward, done = env.step(action.item())
            log_probs.append(dist.log_prob(action))
            rewards.append(reward)
            if done:
                break

        returns, G = [], 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.append(G)
        returns = torch.tensor(returns[::-1], dtype=torch.float32)
        loss = -(torch.stack(log_probs) * returns).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(sum(rewards)); lengths.append(len(rewards))
        if epoch % 300 == 0:
            print(f'Epoch {epoch:4d} | Reward {sum(rewards):4d} | Steps {len(rewards)}')

    # Inference
    state = env.reset()
    path, total = [env.pos], 0
    with torch.no_grad():
        for t in range(30):
            action = model(state).argmax().item()
            state, reward, done = env.step(action)
            path.append(env.pos)
            total += reward
            if done:
                break
    print('Path:', path)
    print('Success:', done, '| Steps:', len(path) - 1, '| Reward:', total)

    # Display maze and learned path
    grid = [['.' for _ in range(4)] for _ in range(4)]
    for x, y in env.walls:
        grid[x][y] = '#'
    arrows = {(-1, 0): '^', (1, 0): 'v', (0, -1): '<', (0, 1): '>'}
    for (x, y), (nx, ny) in zip(path, path[1:]):
        if (x, y) != (nx, ny):
            grid[x][y] = arrows[(nx - x, ny - y)]
    grid[0][0], grid[3][3] = 'S', 'G'
    for row in grid:
        print(' '.join(row))
    visualize(env, path, history, lengths)


def visualize(env, path, history, lengths):
    out = Path('maze_results'); out.mkdir(exist_ok=True)
    for values, name, optimal in [(history, 'Reward', 95), (lengths, 'Steps', 6)]:
        fig, ax = plt.subplots(figsize=(8, 3.5), layout='constrained')
        ax.plot(range(1, len(values)+1), values, alpha=.2, label='Episode')
        w = min(100, len(values))
        avg = torch.tensor(values, dtype=torch.float32).unfold(0, w, 1).mean(1)
        ax.plot(range(w, len(values)+1), avg.numpy(), label='Moving average')
        ax.axhline(optimal, linestyle='--', label='Optimal')
        ax.set(xlabel='Episode', ylabel=name, title=f'Training {name}')
        ax.legend(); fig.savefig(out/f'{name.lower()}.png', dpi=160)

    fig, ax = plt.subplots(figsize=(5, 5), layout='constrained')
    ax.set(xlim=(-.5, 3.5), ylim=(3.5, -.5), aspect='equal', xticks=range(4), yticks=range(4))
    for x in range(4):
        for y in range(4):
            ax.add_patch(Rectangle((y-.5,x-.5),1,1,facecolor='0.25' if (x,y) in env.walls else 'white',edgecolor='0.7'))
    ax.text(0,0,'S',ha='center',va='center',fontsize=14)
    ax.text(3,3,'G',ha='center',va='center',fontsize=14)
    ax.set(xlabel='Column', ylabel='Row')
    trail, = ax.plot([], [], 'o-', lw=2, alpha=.6)
    robot, = ax.plot([], [], 'o', markersize=14)
    def update(i):
        i = min(i, len(path)-1)
        trail.set_data([p[1] for p in path[:i+1]], [p[0] for p in path[:i+1]])
        robot.set_data([path[i][1]], [path[i][0]])
        ax.set_title(f'Learned path | Step {i}/{len(path)-1}')
        return trail, robot
    update(len(path)-1)
    fig.savefig(out/'path.png', dpi=160)
    anim = FuncAnimation(fig, update, frames=len(path)+3, interval=400, repeat=True)
    anim.save(out/'maze.gif', writer=PillowWriter(fps=3), dpi=100)
    print('Saved figures and GIF to', out.resolve())
    plt.show()


if __name__ == '__main__':
    main()
