import gradio as gr
from env import TrafficEnv

def run_steps():
    env = TrafficEnv(render_mode="rgb_array")
    state, _ = env.reset()
    frames = []

    for step in range(10):
        action = step % env.action_space.n
        state, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render())
        if terminated or truncated:
            break

    return frames

with gr.Blocks() as demo:
    gr.Markdown("## Traffic Simulation 🚦")

    gallery = gr.Gallery(label="Simulation Frames")

    btn = gr.Button("Run Simulation")

    btn.click(fn=run_steps, inputs=[], outputs=gallery)

demo.launch(server_name="0.0.0.0", server_port=7860)