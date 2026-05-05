import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection  # mapa de calor

# Mantém referência global para a animação (evita garbage collection)
_ani = None

# ------------------------------------------------------------------
# Parâmetros físicos NOMINAIS (usados no controle / odometria)
# ------------------------------------------------------------------
R_WHEEL = 11e-3      # raio da roda [m]  (11 mm)
L_AXLE  = 150e-3     # entre-eixos [m]   (150 mm)
ROBOT_SIDE = 150e-3  # tamanho do robô 150 x 150 mm em metros

# ------------------------------------------------------------------
# Parâmetros físicos do robô para cálculo de velocidade máxima
# ------------------------------------------------------------------
G_GRAV      = 9.81       # [m/s^2]
M_ROBOT     = 0.180      # [kg] 180 g
DOWNFORCE   = 7.8        # [N]
MU_TIRE     = 1.3        # [-] coeficiente de atrito (assumido)
A_MAX       = 15.0       # [m/s^2] aceleração / frenagem máxima
V_MAX_ROBOT = 7.0        # [m/s] velocidade máxima do robô

# Limite de velocidade angular de roda (a partir de V_MAX_ROBOT)
OMEGA_WHEEL_MAX = V_MAX_ROBOT / R_WHEEL  # [rad/s] ~ 909 rad/s

# Limite de velocidade angular do chassi (a partir de V_MAX_ROBOT e L_AXLE)
W_MAX_CHASSIS = V_MAX_ROBOT / L_AXLE  # [rad/s] ~ 133 rad/s

# Fator para deixar o perfil de velocidade mais conservador
V_PROFILE_SCALE = 1.0

# ------------------------------------------------------------------
# Parâmetros reais da planta (incerteza de modelo)
# ------------------------------------------------------------------
R_PLANT = R_WHEEL * 1
L_PLANT = L_AXLE *  1

# ------------------------------------------------------------------
# Modelo de erros dos sensores
# ------------------------------------------------------------------
GYRO_NOISE_DENSITY_DPS = 0.004
GYRO_BIAS_STD_DPS      = 0.5

ENC_RES_BITS       = 14
ENC_LSB_RAD        = 2.0 * np.pi / (2**ENC_RES_BITS)
ENC_ONL_STD_DEG    = 0.068
ENC_NOISE_STD_RAD  = np.deg2rad(ENC_ONL_STD_DEG)

LINE_NOISE_STD = 0.002
LINE_K_GAIN    = 0.8

# ------------------------------------------------------------------
# Ruídos / perturbações da PLANTA (atuadores, slip)
# ------------------------------------------------------------------
ACT_V_NOISE_STD = 0.05
ACT_W_NOISE_STD = np.deg2rad(1.0)

SLIP_PROB = 0.01
SLIP_MIN, SLIP_MAX = 0.5, 0.9

np.random.seed(0)

# ------------------------------------------------------------------
# Leitura do trajeto otimizado (3 colunas)
# ------------------------------------------------------------------
def carregar_trajeto_mm(filename):
    data = np.loadtxt(filename, delimiter=',')

    x_mm = data[:, 0]
    y_mm = data[:, 1]
    d_mm = data[:, 2]

    x = x_mm / 1000.0
    y = y_mm / 1000.0
    d = d_mm / 1000.0

    return x, y, d

# ------------------------------------------------------------------
# Leitura do trajeto ORIGINAL (2 colunas)
# ------------------------------------------------------------------
def carregar_trajeto_original_mm(filename):
    data = np.loadtxt(filename, delimiter=',')

    x_mm = data[:, 0]
    y_mm = data[:, 1]

    x = x_mm / 1000.0
    y = y_mm / 1000.0
    return x, y

# ------------------------------------------------------------------
# Raio de curvatura ao longo do trajeto
# ------------------------------------------------------------------
def calcular_raios_curvatura(x, y):
    n = len(x)
    R = np.full(n, np.inf)

    if n < 3:
        return R

    for i in range(1, n - 1):
        p0 = np.array([x[i - 1], y[i - 1]])
        p1 = np.array([x[i],     y[i]])
        p2 = np.array([x[i + 1], y[i + 1]])

        a = np.linalg.norm(p1 - p0)
        b = np.linalg.norm(p2 - p1)
        c = np.linalg.norm(p2 - p0)

        if a < 1e-6 or b < 1e-6 or c < 1e-6:
            continue

        area2 = np.abs(np.cross(p1 - p0, p2 - p0))
        if area2 < 1e-9:
            continue

        R[i] = (a * b * c) / (2.0 * area2)

    R[0]  = R[1]
    R[-1] = R[-2]

    return R

# ------------------------------------------------------------------
# Perfil de velocidade máxima ao longo do trajeto (espacial)
# ------------------------------------------------------------------
def calcular_perfil_velocidade_maxima(
    x,
    y,
    v_max_robot=V_MAX_ROBOT,
    a_max=A_MAX,
    m=M_ROBOT,
    downforce=DOWNFORCE,
    mu=MU_TIRE,
    g=G_GRAV,
):
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    if n < 2:
        raise ValueError("Trajeto muito curto para cálculo de velocidade.")

    dx = np.diff(x)
    dy = np.diff(y)
    ds = np.sqrt(dx**2 + dy**2)
    ds[ds < 1e-9] = 1e-9

    R = calcular_raios_curvatura(x, y)

    v_lim = np.full(n, v_max_robot)
    fator = mu * (m * g + downforce) / m

    for i in range(n):
        if R[i] < 2.0:
            v_curve = np.sqrt(R[i] * fator)
            v_lim[i] = min(v_curve, v_max_robot)
        else:
            v_lim[i] = v_max_robot

    v = v_lim.copy()
    v[0]  = 0.0
    v[-1] = 0.0

    # forward (aceleração)
    for i in range(1, n):
        v_max_acc = np.sqrt(max(v[i - 1]**2 + 2.0 * a_max * ds[i - 1], 0.0))
        v[i] = min(v[i], v_max_acc)

    # backward (frenagem)
    for i in range(n - 2, -1, -1):
        v_max_dec = np.sqrt(max(v[i + 1]**2 + 2.0 * a_max * ds[i], 0.0))
        v[i] = min(v[i], v_max_dec)

    return v, R, ds

# ------------------------------------------------------------------
# Tempo de volta a partir de um perfil espacial de velocidade
# ------------------------------------------------------------------
def calcular_tempo_volta_perfil(x, y, v_profile):
    x = np.asarray(x)
    y = np.asarray(y)
    v_profile = np.asarray(v_profile)

    n = len(x)
    if n < 2:
        raise ValueError("Trajeto muito curto para cálculo de tempo de volta.")

    dx = np.diff(x)
    dy = np.diff(y)
    ds = np.sqrt(dx**2 + dy**2)

    t_ref = np.zeros(n)
    for i in range(n - 1):
        v_seg = max(1e-3, 0.5 * (v_profile[i] + v_profile[i + 1]))
        dt_seg = ds[i] / v_seg
        t_ref[i + 1] = t_ref[i] + dt_seg

    T_total = t_ref[-1]
    return T_total

# ------------------------------------------------------------------
# Mapa de calor da velocidade máxima
# ------------------------------------------------------------------
def plot_mapa_calor_velocidade(x, y, v_profile, titulo="Mapa de calor da velocidade máxima"):
    x = np.asarray(x)
    y = np.asarray(y)
    v = np.asarray(v_profile)

    fig, ax = plt.subplots(figsize=(8, 4))

    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    v_seg = 0.5 * (v[:-1] + v[1:])

    lc = LineCollection(
        segments,
        cmap='viridis',
        norm=plt.Normalize(vmin=v_seg.min(), vmax=v_seg.max())
    )
    lc.set_array(v_seg)
    lc.set_linewidth(3)

    line = ax.add_collection(lc)
    ax.plot(x, y, 'k--', linewidth=0.8, alpha=0.4)

    ax.set_aspect('equal', 'box')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(titulo)
    ax.grid(True)

    cbar = fig.colorbar(line, ax=ax)
    cbar.set_label('Velocidade máxima [m/s]')

    plt.tight_layout()

# ------------------------------------------------------------------
# Trajetória de referência usando perfil de velocidade (com unwrap de theta_r)
# ------------------------------------------------------------------
def construir_referencia_velocidade(x, y, d_line, v_profile, dt=0.01):
    """
    Usa o perfil de velocidade espacial v_profile (definido em cada ponto x,y)
    para gerar:
      - uma parametrização temporal do trajeto (t_ref)
      - sinais contínuos em t: x_r(t), y_r(t), theta_r(t), v_r(t), w_r(t).

    Cuidados:
      - np.unwrap em theta_r para evitar saltos de ±π.
      - w_r limitado em ±W_MAX_CHASSIS.
      - w_r suavizado com média móvel (5 pontos) para reduzir picos.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    d_line = np.asarray(d_line)
    v_profile = np.asarray(v_profile)

    dx = np.diff(x)
    dy = np.diff(y)
    ds = np.sqrt(dx**2 + dy**2)

    n = len(x)
    if n < 2:
        raise ValueError("Trajeto muito curto.")

    # tempo associado a cada ponto, usando v_profile
    t_ref = np.zeros(n)
    for i in range(n - 1):
        v_seg = max(1e-3, 0.5 * (v_profile[i] + v_profile[i + 1]))
        dt_seg = ds[i] / v_seg
        t_ref[i + 1] = t_ref[i] + dt_seg

    T_total = t_ref[-1]
    t = np.arange(0.0, T_total, dt)

    # interpola x(t), y(t), d_line(t) e v_profile(t)
    x_r = np.interp(t, t_ref, x)
    y_r = np.interp(t, t_ref, y)
    d_ref = np.interp(t, t_ref, d_line)
    v_spatial_t = np.interp(t, t_ref, v_profile)

    # derivadas de posição
    x_r_dot = np.gradient(x_r, dt)
    y_r_dot = np.gradient(y_r, dt)

    # orientação da trajetória (unwrap para remover saltos de ±π)
    theta_r = np.arctan2(y_r_dot, x_r_dot)
    theta_r = np.unwrap(theta_r)

    # derivada da orientação -> w_r
    theta_r_dot = np.gradient(theta_r, dt)

    # limita w_r na faixa física do chassi
    W_REF_MAX = W_MAX_CHASSIS
    w_r = np.clip(theta_r_dot, -W_REF_MAX, W_REF_MAX)

    # suaviza w_r com média móvel simples (5 amostras)
    kernel = np.ones(5) / 5.0
    w_r = np.convolve(w_r, kernel, mode='same')

    # velocidade linear de referência
    v_r = np.sqrt(x_r_dot**2 + y_r_dot**2)
    v_r = np.minimum(v_r, v_spatial_t)

    return t, x_r, y_r, theta_r, v_r, w_r, d_ref

# ------------------------------------------------------------------
# Controle Kanayama
# ------------------------------------------------------------------
def kanayama_control(x, y, theta, x_r, y_r, theta_r, v_r, w_r,
                     kx=1.0, ky=2.0, ktheta=2.0):
    dx = x_r - x
    dy = y_r - y

    cos_th = np.cos(theta)
    sin_th = np.sin(theta)

    e_x =  cos_th * dx + sin_th * dy
    e_y = -sin_th * dx + cos_th * dy

    e_theta = theta_r - theta
    e_theta = np.arctan2(np.sin(e_theta), np.cos(e_theta))

    v = v_r * np.cos(e_theta) + kx * e_x
    w = w_r + v_r * (ky * e_y + ktheta * np.sin(e_theta))

    return v, w, e_x, e_y, e_theta

# ------------------------------------------------------------------
# Cinemática de roda
# ------------------------------------------------------------------
def velocidades_roda(v, w, R, L):
    omega_r = (2.0 * v + w * L) / (2.0 * R)
    omega_l = (2.0 * v - w * L) / (2.0 * R)
    return omega_r, omega_l

# ------------------------------------------------------------------
# Simulação com controle + EKF + planta ruidosa + sensor de linha
# ------------------------------------------------------------------
def simular_robo_diferencial(
    filename="trajeto_otimizado.txt",
    dt=0.01,
    kx=1.0,
    ky=2.0,
    ktheta=2.0,
    v_max=V_MAX_ROBOT,
    w_max=None,      # limite extra em w_nom (opcional)
    animar=True,
):
    # 1) Trajeto otimizado
    x_path, y_path, d_path = carregar_trajeto_mm(filename)

    # 1a) Trajeto original
    x_orig, y_orig = carregar_trajeto_original_mm("coordenadas.txt")

    # 2) Perfil de velocidade máxima (trajeto otimizado)
    v_profile, R_curv, ds = calcular_perfil_velocidade_maxima(
        x_path,
        y_path,
        v_max_robot=v_max,
        a_max=A_MAX,
        m=M_ROBOT,
        downforce=DOWNFORCE,
        mu=MU_TIRE,
        g=G_GRAV,
    )
    v_profile *= V_PROFILE_SCALE  # perfil mais conservador

    plot_mapa_calor_velocidade(
        x_path,
        y_path,
        v_profile,
        titulo="Mapa de calor da velocidade máxima ao longo do trajeto OTIMIZADO"
    )

    # 3) Referência com perfil de velocidade (otimizado)
    t, x_r, y_r, theta_r, v_r, w_r, d_ref = construir_referencia_velocidade(
        x_path, y_path, d_path, v_profile, dt=dt
    )

    # 3a) Perfil e tempo de volta no trajeto ORIGINAL (mesmo scale)
    v_profile_orig, R_curv_orig, ds_orig = calcular_perfil_velocidade_maxima(
        x_orig,
        y_orig,
        v_max_robot=v_max,
        a_max=A_MAX,
        m=M_ROBOT,
        downforce=DOWNFORCE,
        mu=MU_TIRE,
        g=G_GRAV,
    )
    v_profile_orig *= V_PROFILE_SCALE

    T_orig = calcular_tempo_volta_perfil(x_orig, y_orig, v_profile_orig)
    T_otim = t[-1]

    n_steps = len(t)

    # 4) Estados reais (planta)
    x = np.zeros(n_steps)
    y = np.zeros(n_steps)
    theta = np.zeros(n_steps)
    x[0] = x_r[0]
    y[0] = y_r[0]
    theta[0] = 0.0

    # 5) Históricos de comandos / planta
    v_cmd = np.zeros(n_steps)
    w_cmd = np.zeros(n_steps)
    v_real_hist = np.zeros(n_steps)
    w_real_hist = np.zeros(n_steps)
    omega_r_real = np.zeros(n_steps)
    omega_l_real = np.zeros(n_steps)

    # 6) Rodas reais
    phi_r = np.zeros(n_steps)
    phi_l = np.zeros(n_steps)

    # 7) Medidas
    gyro_meas = np.zeros(n_steps)
    phi_r_meas = np.zeros(n_steps)
    phi_l_meas = np.zeros(n_steps)
    theta_enc = np.zeros(n_steps)
    line_meas = np.zeros(n_steps)

    gyro_bias_real = np.deg2rad(np.random.normal(0.0, GYRO_BIAS_STD_DPS))

    # 8) EKF estado [x, y, theta, b]
    x_hat = np.zeros(n_steps)
    y_hat = np.zeros(n_steps)
    theta_hat = np.zeros(n_steps)
    b_hat = np.zeros(n_steps)

    x_hat[0] = x[0]
    y_hat[0] = y[0]
    theta_hat[0] = theta[0]
    b_hat[0] = 0.0

    P = np.diag([
        (0.01)**2,
        (0.01)**2,
        np.deg2rad(5.0)**2,
        np.deg2rad(5.0)**2
    ])

    q_x     = (0.01)**2
    q_y     = (0.01)**2
    q_theta = np.deg2rad(0.2)**2
    q_bias  = np.deg2rad(0.02)**2
    Q = np.diag([q_x, q_y, q_theta, q_bias])

    R_enc  = np.deg2rad(0.3)**2
    R_line = LINE_NOISE_STD**2

    phi_r_meas[0] = 0.0
    phi_l_meas[0] = 0.0
    theta_enc[0]  = theta_hat[0]

    gyro_sigma_dps = GYRO_NOISE_DENSITY_DPS * np.sqrt(1.0 / dt)
    gyro_sigma_rad = np.deg2rad(gyro_sigma_dps)

    # Limite de aceleração linear
    dv_max = A_MAX * dt
    v_cmd_prev = 0.0

    # ------------------------------------------------------------------
    # Simulação
    # ------------------------------------------------------------------
    for k in range(n_steps - 1):
        # 1) Controle Kanayama
        v_nom, w_nom, _, _, _ = kanayama_control(
            x_hat[k], y_hat[k], theta_hat[k],
            x_r[k],  y_r[k],  theta_r[k],
            v_r[k],  w_r[k],
            kx=kx, ky=ky, ktheta=ktheta
        )

        # Limite físico em w do chassi
        w_nom = np.clip(w_nom, -W_MAX_CHASSIS, W_MAX_CHASSIS)

        # Limite extra em w_nom, se w_max fornecido
        if w_max is not None:
            w_nom = np.clip(w_nom, -w_max, w_max)

        # 2) Limita aceleração linear (rampa em v_cmd)
        v_des = np.clip(v_nom,
                        v_cmd_prev - dv_max,
                        v_cmd_prev + dv_max)

        if v_max is not None:
            v_des = np.clip(v_des, -v_max, v_max)
            # se não quiser ré:
            # v_des = np.clip(v_des, 0.0, v_max)

        v_cmd[k] = v_des
        w_cmd[k] = w_nom
        v_cmd_prev = v_des

        # 3) Planta: ruído em v e w
        v_real = v_des + np.random.normal(0.0, ACT_V_NOISE_STD)
        w_real = w_nom + np.random.normal(0.0, ACT_W_NOISE_STD)

        if np.random.rand() < SLIP_PROB:
            fator = np.random.uniform(SLIP_MIN, SLIP_MAX)
            v_real *= fator

        if v_max is not None:
            v_real = np.clip(v_real, -v_max, v_max)
        if w_max is not None:
            w_real = np.clip(w_real, -w_max, w_max)

        # 3a) Velocidades de roda
        omega_r, omega_l = velocidades_roda(v_real, w_real, R=R_PLANT, L=L_PLANT)

        # 3b) Limite de velocidade angular das rodas
        omega_r = np.clip(omega_r, -OMEGA_WHEEL_MAX, OMEGA_WHEEL_MAX)
        omega_l = np.clip(omega_l, -OMEGA_WHEEL_MAX, OMEGA_WHEEL_MAX)

        # 3c) Recalcula v_real e w_real a partir das rodas limitadas
        v_real = R_PLANT * (omega_r + omega_l) / 2.0
        w_real = R_PLANT * (omega_r - omega_l) / L_PLANT

        v_real_hist[k] = v_real
        w_real_hist[k] = w_real
        omega_r_real[k] = omega_r
        omega_l_real[k] = omega_l

        # 4) Atualiza estado real
        x[k+1] = x[k] + v_real * np.cos(theta[k]) * dt
        y[k+1] = y[k] + v_real * np.sin(theta[k]) * dt
        theta[k+1] = theta[k] + w_real * dt
        theta[k+1] = np.arctan2(np.sin(theta[k+1]), np.cos(theta[k+1]))

        phi_r[k+1] = phi_r[k] + omega_r * dt
        phi_l[k+1] = phi_l[k] + omega_l * dt

        # 5) Sensor de linha
        nx_path = -np.sin(theta_r[k+1])
        ny_path =  np.cos(theta_r[k+1])

        dx_path = x[k+1] - x_r[k+1]
        dy_path = y[k+1] - y_r[k+1]
        e_y_path_real = nx_path * dx_path + ny_path * dy_path
        d_line_real = d_ref[k+1] + e_y_path_real
        line_meas[k+1] = d_line_real + np.random.normal(0.0, LINE_NOISE_STD)

        # 6) IMU + encoders
        gyro_meas[k] = w_real + gyro_bias_real + np.random.normal(0.0, gyro_sigma_rad)

        phi_r_noisy = phi_r[k+1] + np.random.normal(0.0, ENC_NOISE_STD_RAD)
        phi_l_noisy = phi_l[k+1] + np.random.normal(0.0, ENC_NOISE_STD_RAD)
        phi_r_meas[k+1] = np.round(phi_r_noisy / ENC_LSB_RAD) * ENC_LSB_RAD
        phi_l_meas[k+1] = np.round(phi_l_noisy / ENC_LSB_RAD) * ENC_LSB_RAD

        dphi_r = phi_r_meas[k+1] - phi_r_meas[k]
        dphi_l = phi_l_meas[k+1] - phi_l_meas[k]

        v_enc = R_WHEEL / (2.0 * dt) * (dphi_r + dphi_l)
        dtheta_enc = (R_WHEEL / L_AXLE) * (dphi_r - dphi_l)
        theta_enc[k+1] = theta_enc[k] + dtheta_enc

        # 7) EKF predição
        Xk = np.array([x_hat[k], y_hat[k], theta_hat[k], b_hat[k]])
        th_k = Xk[2]
        b_k  = Xk[3]

        x_pred = Xk[0] + v_enc * np.cos(th_k) * dt
        y_pred = Xk[1] + v_enc * np.sin(th_k) * dt
        theta_pred = th_k + (gyro_meas[k] - b_k) * dt
        theta_pred = np.arctan2(np.sin(theta_pred), np.cos(theta_pred))
        b_pred = b_k

        X_pred = np.array([x_pred, y_pred, theta_pred, b_pred])

        F = np.array([
            [1.0, 0.0, -v_enc * np.sin(th_k) * dt, 0.0],
            [0.0, 1.0,  v_enc * np.cos(th_k) * dt, 0.0],
            [0.0, 0.0,  1.0,                     -dt],
            [0.0, 0.0,  0.0,                      1.0]
        ])
        P = F @ P @ F.T + Q

        # Update com theta_enc
        z_enc = theta_enc[k+1]
        H_enc = np.array([[0.0, 0.0, 1.0, 0.0]])
        h_enc = X_pred[2]
        y_enc_res = z_enc - h_enc
        y_enc_res = np.arctan2(np.sin(y_enc_res), np.cos(y_enc_res))
        S_enc = H_enc @ P @ H_enc.T + R_enc
        K_enc = (P @ H_enc.T) / S_enc
        X_upd = X_pred + (K_enc.flatten() * y_enc_res)
        I4 = np.eye(4)
        P = (I4 - K_enc @ H_enc) @ P

        # Update com sensor de linha
        z_line = line_meas[k+1] - d_ref[k+1]
        dx_hat_path = X_upd[0] - x_r[k+1]
        dy_hat_path = X_upd[1] - y_r[k+1]
        h_line = nx_path * dx_hat_path + ny_path * dy_hat_path
        y_line_res = z_line - h_line
        H_line = np.array([[nx_path, ny_path, 0.0, 0.0]])
        S_line = H_line @ P @ H_line.T + R_line
        K_line = (P @ H_line.T) / S_line
        X_upd2 = X_upd + (K_line.flatten() * y_line_res)
        P = (I4 - K_line @ H_line) @ P

        x_hat[k+1]     = X_upd2[0]
        y_hat[k+1]     = X_upd2[1]
        theta_hat[k+1] = np.arctan2(np.sin(X_upd2[2]), np.cos(X_upd2[2]))
        b_hat[k+1]     = X_upd2[3]

    # Erros de ESTIMATIVA
    ex_est = x_hat - x
    ey_est = y_hat - y
    etheta_est = np.arctan2(np.sin(theta_hat - theta), np.cos(theta_hat - theta))

    # Informações principais
    print("=== Tempos de volta (mesmas condições dinâmicas) ===")
    print(f"Tempo total de volta (referência OTIMIZADA): {T_otim:.2f} s")
    print(f"Tempo total de volta (trajeto ORIGINAL)    : {T_orig:.2f} s")
    print(f"Diferença (ORIGINAL - OTIMIZADO)           : {T_orig - T_otim:.2f} s")
    print()
    print(f"Velocidade real máxima: {v_real_hist.max():.2f} m/s "
          f"({v_real_hist.max() * 3.6:.1f} km/h)")
    print(f"Velocidade de referência máxima: {v_r.max():.2f} m/s "
          f"({v_r.max() * 3.6:.1f} km/h)")
    print(f"Velocidade angular de roda máxima: {np.max(np.abs(omega_r_real)): .1f} rad/s")

    # ------------------------------------------------------------------
    # PLOTS
    # ------------------------------------------------------------------

    # 1) Trajetórias
    plt.figure(figsize=(10, 5))
    plt.plot(x_orig, y_orig, 'g:', label='Trajeto original (coordenadas.txt)')
    plt.plot(x_r, y_r, 'r--', label='Trajetória de referência (com perfil de velocidade)')
    plt.plot(x, y, 'b', label='Trajetória do robô (real, planta ruidosa)')
    plt.plot(x_hat, y_hat, 'k', label='Trajetória estimada (EKF completo)')

    plt.xlabel('x [m]')
    plt.ylabel('y [m]')
    plt.title('Trajetórias')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # 2) Comandos vs velocidades reais
    plt.figure(figsize=(10, 8))
    plt.subplot(3, 1, 1)
    plt.plot(t, v_r, label='v_ref (perfil)')
    plt.plot(t, v_cmd, label='v_cmd')
    plt.plot(t, v_real_hist, label='v_real (planta)')
    if v_max is not None:
        plt.hlines([v_max, -v_max], t[0], t[-1],
                   colors='r', linestyles='dashed', label='±v_max')
    plt.ylabel('v [m/s]')
    plt.grid(True)
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(t, w_cmd, label='w_cmd')
    plt.plot(t, w_real_hist, label='w_real (planta)')
    plt.hlines([W_MAX_CHASSIS, -W_MAX_CHASSIS], t[0], t[-1],
               colors='m', linestyles='dashed', label='±W_MAX_CHASSIS')
    plt.ylabel('w [rad/s]')
    plt.grid(True)
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(t, omega_r_real, label='ω_r (real)')
    plt.plot(t, omega_l_real, label='ω_l (real)')
    plt.hlines([OMEGA_WHEEL_MAX, -OMEGA_WHEEL_MAX], t[0], t[-1],
               colors='r', linestyles='dashed', label='±ω_wheel_max')
    plt.xlabel('t [s]')
    plt.ylabel('ω [rad/s]')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # 3) Erros de ESTIMATIVA
    plt.figure(figsize=(10, 8))
    plt.subplot(3, 1, 1)
    plt.plot(t, ex_est, label='e_x (estimativa - real)')
    plt.ylabel('e_x [m]')
    plt.grid(True)
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(t, ey_est, label='e_y (estimativa - real)')
    plt.ylabel('e_y [m]')
    plt.grid(True)
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(t, np.rad2deg(etheta_est), label='e_theta (estimativa - real)')
    plt.xlabel('t [s]')
    plt.ylabel('e_theta [graus]')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if animar:
        global _ani
        _ani = animar_robo(t, x, y, theta, x_r, y_r, dt)

    plt.show()

    return t, x, y, theta, x_hat, y_hat, theta_hat

# ------------------------------------------------------------------
# Animação (tempo ~real)
# ------------------------------------------------------------------
def animar_robo(t, x, y, theta, x_r, y_r, dt):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x_r, y_r, 'r--', label='Trajetória de referência')

    traj_line, = ax.plot([], [], 'b-', lw=2, label='Trajetória percorrida')
    robo_ponto, = ax.plot([], [], 'ko', ms=4, label='Centro do robô')
    heading_line, = ax.plot([], [], 'k-', lw=2)
    robot_body_line, = ax.plot([], [], 'k-', lw=2)

    margem = 0.1 * max((x_r.max() - x_r.min()), (y_r.max() - y_r.min()))
    if margem == 0:
        margem = 0.5
    ax.set_xlim(x_r.min() - margem, x_r.max() + margem)
    ax.set_ylim(y_r.min() - margem, y_r.max() + margem)
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title('Animação do robô (Kanayama + EKF + perfil de velocidade)')
    ax.legend(loc='best')

    seta_len = max(ROBOT_SIDE, margem * 0.3)

    half = ROBOT_SIDE / 2.0
    base_corners = np.array([
        [-half, -half],
        [ half, -half],
        [ half,  half],
        [-half,  half],
        [-half, -half],
    ])

    def init():
        xr0, yr0, th0 = x[0], y[0], theta[0]
        traj_line.set_data([xr0], [yr0])
        robo_ponto.set_data([xr0], [yr0])

        xh0 = xr0 + seta_len * np.cos(th0)
        yh0 = yr0 + seta_len * np.sin(th0)
        heading_line.set_data([xr0, xh0], [yr0, yh0])

        c0, s0 = np.cos(th0), np.sin(th0)
        R0 = np.array([[c0, -s0],
                       [s0,  c0]])
        rotated0 = base_corners @ R0.T
        rotated0[:, 0] += xr0
        rotated0[:, 1] += yr0
        robot_body_line.set_data(rotated0[:, 0], rotated0[:, 1])

        return traj_line, robo_ponto, heading_line, robot_body_line

    def update(frame):
        traj_line.set_data(x[:frame+1], y[:frame+1])

        xr = x[frame]
        yr = y[frame]
        th = theta[frame]
        robo_ponto.set_data([xr], [yr])

        xh = xr + seta_len * np.cos(th)
        yh = yr + seta_len * np.sin(th)
        heading_line.set_data([xr, xh], [yr, yh])

        c, s = np.cos(th), np.sin(th)
        R_rot = np.array([[c, -s],
                          [s,  c]])
        rotated = base_corners @ R_rot.T
        rotated[:, 0] += xr
        rotated[:, 1] += yr
        robot_body_line.set_data(rotated[:, 0], rotated[:, 1])

        return traj_line, robo_ponto, heading_line, robot_body_line

    target_dt_anim = 0.02  # 20 ms
    passo = max(1, int(target_dt_anim / dt))
    frames = range(0, len(t), passo)

    ani = FuncAnimation(
        fig, update, frames=frames,
        init_func=init, blit=True,
        interval=target_dt_anim * 1000,
        repeat=False
    )

    return ani

if __name__ == "__main__":
    dt = 0.01
    simular_robo_diferencial(
        filename="trajeto_otimizado.txt",
        dt=dt,
        kx=5.0,
        ky=2.0,
        ktheta=2.0,
        v_max=V_MAX_ROBOT,
        w_max=None,
        animar=True,
    )