from env import TrafficEnv

def run_env():
    env = TrafficEnv(render_mode=None)  # No rendering needed for console
    state, _ = env.reset()
    print("Initial observation:", state)

    done = False
    step_count = 0

    while not done and step_count < 10:
        # Alternate action 0 and 1
        action = step_count % env.action_space.n
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        print(f"Step {step_count + 1}")
        print("Action:", action)
        print("Observation:", state)
        print("Reward:", reward)
        print("Done:", done)
        print("Info:", info)
        print("----------------------")

        step_count += 1

if __name__ == "__main__":
    run_env()