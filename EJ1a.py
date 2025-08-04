import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import approx_fprime

class HalleyMethod:
    """
    Implementación del Método de Halley para encontrar raíces de funciones no-lineales.
    Utiliza la expansión de Taylor hasta la segunda derivada.
    """
    
    def __init__(self, func, x0, tol=1e-10, max_iter=100):
        """
        Parámetros:
        func: función a la que encontrar raíces
        x0: valor inicial
        tol: tolerancia
        max_iter: máximo número de iteraciones
        """
        self.func = func
        self.x0 = x0
        self.tol = tol
        self.max_iter = max_iter
        self.iterations = []
        self.errors = []
        
    def derivative(self, x, order=1):
        """Calcula la derivada numérica de orden 1 o 2"""
        if order == 1:
            # Primera derivada usando diferencias finitas
            h = 1e-8
            return (self.func(x + h) - self.func(x - h)) / (2 * h)
        elif order == 2:
            # Segunda derivada usando diferencias finitas
            h = 1e-6
            return (self.func(x + h) - 2*self.func(x) + self.func(x - h)) / (h**2)
        else:
            raise ValueError("Solo se soportan derivadas de orden 1 y 2")
    
    def halley_iteration(self, x):
        """
        Fórmula del método de Halley:
        x_{n+1} = x_n - (2*f(x_n)*f'(x_n)) / (2*[f'(x_n)]² - f(x_n)*f''(x_n))
        """
        f_x = self.func(x)
        f_prime = self.derivative(x, 1)
        f_double_prime = self.derivative(x, 2)
        
        # Verificar condiciones para evitar división por cero
        denominator = 2 * f_prime**2 - f_x * f_double_prime
        
        if abs(denominator) < 1e-15:
            raise ValueError(f"División por cero en x = {x}")
        
        return x - (2 * f_x * f_prime) / denominator
    
    def solve(self):
        """Ejecuta el método de Halley"""
        x = self.x0
        self.iterations = [x]
        
        for i in range(self.max_iter):
            try:
                x_new = self.halley_iteration(x)
                error = abs(x_new - x)
                self.errors.append(error)
                
                print(f"Iteración {i+1}: x = {x_new:.10f}, error = {error:.2e}")
                
                if error < self.tol:
                    print(f"Convergencia alcanzada en {i+1} iteraciones")
                    return x_new, i+1
                
                self.iterations.append(x_new)
                x = x_new
                
            except ValueError as e:
                print(f"Error en iteración {i+1}: {e}")
                break
        
        print(f"Máximo de iteraciones alcanzado")
        return x, self.max_iter
    
    def convergence_order(self):
        """Calcula el orden de convergencia"""
        if len(self.errors) < 3:
            return "Insuficientes datos para calcular orden"
        
        # Usar los últimos 3 errores para estimar el orden
        e1, e2, e3 = self.errors[-3:]
        if e2 == 0 or e1 == 0:
            return "Error cero encontrado"
        
        try:
            order = np.log(e3/e2) / np.log(e2/e1)
            return order
        except:
            return "No se pudo calcular"

# Función de prueba: f(x) = x³ - 2x - 5 (raíz aproximada en x ≈ 2.094)
def test_function(x):
    return x**3 - 2*x - 5

# Función auxiliar para derivada numérica (para Newton-Raphson)
def numerical_derivative(func, x, h=1e-8):
    """Derivada numérica usando diferencias centrales"""
    return (func(x + h) - func(x - h)) / (2 * h)

# Condiciones que debe cumplir la función:
print("CONDICIONES PARA APLICAR EL MÉTODO DE HALLEY:")
print("1. La función debe ser dos veces diferenciable")
print("2. f'(x) ≠ 0 en el intervalo de interés")
print("3. 2[f'(x)]² - f(x)f''(x) ≠ 0")
print("4. Buen valor inicial cercano a la raíz")
print("\n" + "="*50)

# Prueba del método
print("PRUEBA CON f(x) = x³ - 2x - 5")
halley = HalleyMethod(test_function, x0=2.0)
root, iterations = halley.solve()

print(f"\nRaíz encontrada: {root:.10f}")
print(f"Verificación f({root:.6f}) = {test_function(root):.2e}")
print(f"Orden de convergencia: {halley.convergence_order():.3f}")

# Comparación con método de Newton-Raphson
def newton_raphson(func, x0, tol=1e-10, max_iter=100):
    """Método de Newton-Raphson para comparación"""
    x = x0
    for i in range(max_iter):
        f_x = func(x)
        f_prime = numerical_derivative(func, x)
        
        if abs(f_prime) < 1e-15:
            break
            
        x_new = x - f_x / f_prime
        if abs(x_new - x) < tol:
            return x_new, i+1
        x = x_new
    return x, max_iter

print("\n" + "="*50)
print("COMPARACIÓN CON NEWTON-RAPHSON:")
newton_root, newton_iter = newton_raphson(test_function, 2.0)
print(f"Newton-Raphson: {newton_iter} iteraciones, raíz = {newton_root:.10f}")
print(f"Halley: {iterations} iteraciones, raíz = {root:.10f}")

# Gráfico de la función
x_plot = np.linspace(1, 3, 1000)
y_plot = [test_function(x) for x in x_plot]

plt.figure(figsize=(10, 6))
plt.plot(x_plot, y_plot, 'b-', label='f(x) = x³ - 2x - 5')
plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
plt.axvline(x=root, color='r', linestyle='--', alpha=0.7, label=f'Raíz ≈ {root:.3f}')
plt.plot(root, 0, 'ro', markersize=8, label='Raíz encontrada')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Función de prueba y raíz encontrada')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print("\nJUSTIFICACIÓN DEL MÉTODO:")
print("El método de Halley usa la expansión de Taylor de segundo orden:")
print("f(x) ≈ f(x₀) + f'(x₀)(x-x₀) + f''(x₀)(x-x₀)²/2")
print("Al igualar a cero y resolver para x, obtenemos la fórmula de iteración.")
print("Orden de convergencia teórico: 3 (cúbico)")