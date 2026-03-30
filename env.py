import numpy as np
import gymnasium as gym
from gymnasium import spaces
import cv2

class TrafficEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None):
        super().__init__()
        self.observation_space = spaces.Box(low=0, high=10, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0
        self.max_steps = 10
        self.render_mode = render_mode

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0
        info = {}
        return self.state, info

    def step(self, action):
        self.state = np.clip(self.state + action, 0, 10)
        reward = 1.0
        self.steps += 1
        terminated = self.steps >= self.max_steps
        truncated = False
        info = {}
        return self.state, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            img = np.zeros((200, 200, 3), dtype=np.uint8)
            text = f"Step {self.steps}: {self.state}"
            cv2.putText(img, text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            return img

    def close(self):
        pass