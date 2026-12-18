import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

episode = np.load("dataset/demo/episode_0000.npz")
images = episode["obs"]
actions = episode["actions"]

print("Форма obs:", images.shape)
print("Форма actions:", actions.shape)

steps = [0, 10, 20, len(images) - 1]
fig, axes = plt.subplots(1, len(steps), figsize=(20, 5))

for ax, step in zip(axes, steps):
    action = actions[step]
    print(f"Шаг {step}: {action}")

    ax.imshow(images[step])
    ax.set_title(f"Шаг {step}")
    ax.set_xlabel(np.array2string(action, precision=2, separator=", "))
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.savefig("episode_frames.png", dpi=150, bbox_inches="tight")
print("Изображение сохранено: episode_frames.png")
