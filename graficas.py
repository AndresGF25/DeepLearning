import numpy as np
import matplotlib.pyplot as plt

# Definir las funciones de activación
def sigmoid(x):
    """Función Sigmoide: 1 / (1 + e^(-x))"""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # clip para evitar overflow

def tanh(x):
    """Función Tangente Hiperbólica"""
    return np.tanh(x)

def relu(x):
    """Función ReLU: max(0, x)"""
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    """Función Leaky ReLU: max(alpha*x, x)"""
    return np.where(x > 0, x, alpha * x)

def elu(x, alpha=1.0):
    """Función ELU: x si x > 0, alpha*(e^x - 1) si x <= 0"""
    return np.where(x > 0, x, alpha * (np.exp(np.clip(x, -500, 500)) - 1))

# Crear rango de valores x
x = np.linspace(-5, 5, 1000)

# Calcular los valores y para cada función
y_sigmoid = sigmoid(x)
y_tanh = tanh(x)
y_relu = relu(x)
y_leaky_relu = leaky_relu(x)
y_elu = elu(x)

# Configurar la figura con subplots
fig, axes = plt.subplots(2, 3, figsize=(10, 5))
fig.suptitle('Funciones de Activación en Redes Neuronales', fontsize=16, fontweight='bold')

# Función Sigmoide
axes[0, 0].plot(x, y_sigmoid, 'b-', linewidth=2, label='Sigmoid')
axes[0, 0].set_title('Sigmoide', fontweight='bold')
axes[0, 0].set_xlabel('x')
axes[0, 0].set_ylabel('f(x)')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axhline(y=0, color='k', linewidth=0.5)
axes[0, 0].axvline(x=0, color='k', linewidth=0.5)
axes[0, 0].set_ylim(-0.1, 1.1)

# Función Tanh
axes[0, 1].plot(x, y_tanh, 'r-', linewidth=2, label='Tanh')
axes[0, 1].set_title('Tangente Hiperbólica (Tanh)', fontweight='bold')
axes[0, 1].set_xlabel('x')
axes[0, 1].set_ylabel('f(x)')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].axhline(y=0, color='k', linewidth=0.5)
axes[0, 1].axvline(x=0, color='k', linewidth=0.5)
axes[0, 1].set_ylim(-1.1, 1.1)

# Función ReLU
axes[0, 2].plot(x, y_relu, 'g-', linewidth=2, label='ReLU')
axes[0, 2].set_title('ReLU (Rectified Linear Unit)', fontweight='bold')
axes[0, 2].set_xlabel('x')
axes[0, 2].set_ylabel('f(x)')
axes[0, 2].grid(True, alpha=0.3)
axes[0, 2].axhline(y=0, color='k', linewidth=0.5)
axes[0, 2].axvline(x=0, color='k', linewidth=0.5)
axes[0, 2].set_ylim(-0.5, 5)

# Función Leaky ReLU
axes[1, 0].plot(x, y_leaky_relu, 'm-', linewidth=2, label='Leaky ReLU')
axes[1, 0].set_title('Leaky ReLU', fontweight='bold')
axes[1, 0].set_xlabel('x')
axes[1, 0].set_ylabel('f(x)')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].axhline(y=0, color='k', linewidth=0.5)
axes[1, 0].axvline(x=0, color='k', linewidth=0.5)
axes[1, 0].set_ylim(-0.5, 5)

# Función ELU
axes[1, 1].plot(x, y_elu, 'c-', linewidth=2, label='ELU')
axes[1, 1].set_title('ELU (Exponential Linear Unit)', fontweight='bold')
axes[1, 1].set_xlabel('x')
axes[1, 1].set_ylabel('f(x)')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axhline(y=0, color='k', linewidth=0.5)
axes[1, 1].axvline(x=0, color='k', linewidth=0.5)
axes[1, 1].set_ylim(-1.5, 5)

# Comparación de todas las funciones
axes[1, 2].plot(x, y_sigmoid, 'b-', linewidth=2, label='Sigmoid', alpha=0.8)
axes[1, 2].plot(x, y_tanh, 'r-', linewidth=2, label='Tanh', alpha=0.8)
axes[1, 2].plot(x, y_relu, 'g-', linewidth=2, label='ReLU', alpha=0.8)
axes[1, 2].plot(x, y_leaky_relu, 'm-', linewidth=2, label='Leaky ReLU', alpha=0.8)
axes[1, 2].plot(x, y_elu, 'c-', linewidth=2, label='ELU', alpha=0.8)
axes[1, 2].set_title('Comparación de Todas las Funciones', fontweight='bold')
axes[1, 2].set_xlabel('x')
axes[1, 2].set_ylabel('f(x)')
axes[1, 2].grid(True, alpha=0.3)
axes[1, 2].axhline(y=0, color='k', linewidth=0.5)
axes[1, 2].axvline(x=0, color='k', linewidth=0.5)
axes[1, 2].legend(loc='upper left', fontsize=8)
axes[1, 2].set_ylim(-1.5, 5)

# Ajustar el espaciado entre subplots
plt.tight_layout()

# Mostrar el gráfico
plt.show()

# Imprimir información sobre las funciones
print("=== FUNCIONES DE ACTIVACIÓN ===")
print("\n1. SIGMOIDE:")
print("   - Rango: (0, 1)")
print("   - Ventajas: Suave, diferenciable")
print("   - Desventajas: Vanishing gradient, no centrada en cero")

print("\n2. TANH:")
print("   - Rango: (-1, 1)")
print("   - Ventajas: Centrada en cero, suave")
print("   - Desventajas: Vanishing gradient")

print("\n3. ReLU:")
print("   - Rango: [0, ∞)")
print("   - Ventajas: Simple, evita vanishing gradient")
print("   - Desventajas: Dying ReLU problem")

print("\n4. LEAKY ReLU:")
print("   - Rango: (-∞, ∞)")
print("   - Ventajas: Evita dying ReLU, permite gradientes negativos")
print("   - Desventajas: Parámetro adicional (alpha)")

print("\n5. ELU:")
print("   - Rango: (-α, ∞)")
print("   - Ventajas: Suave, media cercana a cero")
print("   - Desventajas: Computacionalmente más costosa")
