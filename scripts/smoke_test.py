"""Kurulum testi: Jackdaw ortamı açılıyor mu, rastgele ajan oynuyor mu, PPO kuruluyor mu?

Çalıştırma:  uv run python scripts/smoke_test.py
"""

import time

import numpy as np
from sb3_contrib import MaskablePPO

from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter


def make_env():
    return BalatroGymnasiumEnv(adapter_factory=DirectAdapter, stakes=[1])


def main():
    env = make_env()
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)

    # 1) Rastgele (yasal) ajan ile birkaç oyun
    rng = np.random.default_rng(0)
    steps, t0 = 0, time.perf_counter()
    for ep in range(20):
        obs, info = env.reset(seed=ep)
        done, ep_ret, ep_len = False, 0.0, 0
        while not done:
            legal = np.flatnonzero(env.action_masks())
            obs, r, term, trunc, info = env.step(int(rng.choice(legal)))
            ep_ret += r
            ep_len += 1
            done = term or trunc
        steps += ep_len
        if ep < 3:
            print(f"  episode {ep}: return={ep_ret:.2f} length={ep_len}")
    dt = time.perf_counter() - t0
    print(f"Random agent: 20 episodes, {steps} steps, {steps / dt:,.0f} steps/s")

    # 2) Oyuncunun gördüğü durum (video/görselleştirme için kullanılacak)
    env.reset(seed=123)
    view = env.player_view()
    print("player_view keys:", list(view)[:15])

    # 3) MaskablePPO kısa eğitim (sadece çalıştığını görmek için)
    model = MaskablePPO("MultiInputPolicy", make_env(), n_steps=256, batch_size=64, verbose=0)
    t0 = time.perf_counter()
    model.learn(total_timesteps=2048)
    print(f"MaskablePPO: 2048 timesteps trained in {time.perf_counter() - t0:.1f}s")
    print("KURULUM TAMAM")


if __name__ == "__main__":
    main()
