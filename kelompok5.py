import tkinter as tk
from tkinter import scrolledtext
import math

# === PSO FUNCTIONS ===
def decode(bits):
    return int("".join(str(b) for b in bits), 2)

def fitness(x):
    return (x - 5)**2 + 10

def sigmoid(v):
    return 1.0 / (1.0 + math.exp(-v))


# === GUI PSO Runner ===
def run_pso():

    # Clear log
    log.delete(1.0, tk.END)

    # Parameters fixed based on soal
    w  = 0.5
    c1 = 1.0
    c2 = 1.0

    r1 = [0.2, 0.4, 0.6, 0.8]
    r2 = [0.9, 0.7, 0.5, 0.3]
    random_check = [0.7, 0.2, 0.8, 0.4]

    particles = [
        [0,0,1,0],  # 2
        [1,0,0,0],  # 8
        [1,1,0,0]   # 12
    ]

    velocities = [
        [0,0,0,0],
        [0,0,0,0],
        [0,0,0,0]
    ]

    pbest_pos = [p[:] for p in particles]
    pbest_fit = [ fitness(decode(p)) for p in particles ]

    # gBest awal
    gi = pbest_fit.index(min(pbest_fit))
    gbest_pos = pbest_pos[gi][:]
    gbest_fit = pbest_fit[gi]

    log.insert(tk.END, "=== ITERASI 0 (INITIAL) ===\n")
    for i,p in enumerate(particles):
        log.insert(tk.END, f"Particle {i+1}: bits={p}, x={decode(p)}, fitness={fitness(decode(p))}\n")
    log.insert(tk.END, f"gBest = {gbest_pos}, x={decode(gbest_pos)}, fitness={gbest_fit}\n\n")

    # ============================
    # RUN 2 ITERASI
    # ============================
    for iteration in range(1, 3):
        log.insert(tk.END, f"\n========== ITERASI {iteration} ==========\n")

        for i in range(3):  # 3 particles
            log.insert(tk.END, f"\n-- Particle {i+1} --\n")

            for d in range(4):  # 4 bits
                v_old = velocities[i][d]
                velocities[i][d] = (
                    w * v_old
                    + c1 * r1[d] * (pbest_pos[i][d] - particles[i][d])
                    + c2 * r2[d] * (gbest_pos[d] - particles[i][d])
                )

                v_new = velocities[i][d]
                s = sigmoid(v_new)
                new_bit = 1 if s > random_check[d] else 0

                log.insert(tk.END,
                           f" dim {d+1}: v_old={v_old:.4f}, v_new={v_new:.4f}, "
                           f"s={s:.4f}, rand={random_check[d]}, bit->{new_bit}\n"
                           )

                particles[i][d] = new_bit

            x_new = decode(particles[i])
            f_new = fitness(x_new)

            log.insert(tk.END,
                       f"   New bits = {particles[i]}, x={x_new}, fitness={f_new}\n")

            # Update pBest
            if f_new < pbest_fit[i]:
                pbest_fit[i] = f_new
                pbest_pos[i] = particles[i][:]
                log.insert(tk.END, "   pBest updated!\n")

        # Update gBest
        gi = pbest_fit.index(min(pbest_fit))
        gbest_pos = pbest_pos[gi][:]
        gbest_fit = pbest_fit[gi]

        log.insert(tk.END,
                   f"\n>>> gBest iter {iteration}: {gbest_pos}, "
                   f"x={decode(gbest_pos)}, fitness={gbest_fit}\n")

    log.insert(tk.END, "\n=== PSO Selesai ===\n")
    log.insert(tk.END, f"Hasil Akhir gBest = {gbest_pos} -> x={decode(gbest_pos)}, fitness={gbest_fit}\n")


# === GUI BUILD ===
root = tk.Tk()
root.title("PSO Binary GUI")

frame = tk.Frame(root)
frame.pack(padx=10, pady=10)

title = tk.Label(frame, text="Particle Swarm Optimization (Binary) - 2 Iterasi")
title.pack()

btn = tk.Button(frame, text="Run PSO", command=run_pso, width=20, height=2, bg="lightblue")
btn.pack(pady=10)

log = scrolledtext.ScrolledText(frame, width=80, height=30)
log.pack()

root.mainloop()