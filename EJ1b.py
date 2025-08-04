import numpy as np
import matplotlib.pyplot as plt
import time

def numerical_derivative(func, x, order=1, h=1e-8):
    """
    Calcula la derivada numérica de una función usando diferencias finitas.
    
    Parámetros:
    func: función a derivar
    x: punto donde evaluar la derivada
    order: orden de la derivada (1 o 2)
    h: paso para diferencias finitas
    """
    if order == 1:
        # Primera derivada usando diferencias centrales
        return (func(x + h) - func(x - h)) / (2 * h)
    elif order == 2:
        # Segunda derivada usando diferencias finitas
        return (func(x + h) - 2*func(x) + func(x - h)) / (h**2)
    else:
        raise ValueError("Solo se soportan derivadas de orden 1 y 2")

class HybridRootFinder:
    """
    Método híbrido que combina Halley y Bisección para mayor robustez.
    """
    
    def __init__(self, func, a, b, tol=1e-10, max_iter=100):
        """
        Parámetros:
        func: función objetivo
        a, b: intervalo inicial [a,b] donde f(a)*f(b) < 0
        tol: tolerancia
        max_iter: máximo número de iteraciones
        """
        self.func = func
        self.a = a
        self.b = b
        self.tol = tol
        self.max_iter = max_iter
        self.iterations_log = []
        
        # Verificar que hay cambio de signo
        if func(a) * func(b) >= 0:
            raise ValueError("f(a) y f(b) deben tener signos opuestos")
    
    def derivative(self, x, order=1):
        """Calcula derivada numérica"""
        return numerical_derivative(self.func, x, order=order)
    
    def is_halley_safe(self, x):
        """Verifica si es seguro aplicar Halley en x"""
        try:
            f_x = self.func(x)
            f_prime = self.derivative(x, 1)
            f_double_prime = self.derivative(x, 2)
            
            # Condiciones de seguridad
            if abs(f_prime) < 1e-12:
                return False
            
            denominator = 2 * f_prime**2 - f_x * f_double_prime
            if abs(denominator) < 1e-12:
                return False
                
            return True
        except:
            return False
    
    def halley_step(self, x):
        """Un paso del método de Halley"""
        f_x = self.func(x)
        f_prime = self.derivative(x, 1)
        f_double_prime = self.derivative(x, 2)
        
        denominator = 2 * f_prime**2 - f_x * f_double_prime
        return x - (2 * f_x * f_prime) / denominator
    
    def bisection_step(self, a, b):
        """Un paso del método de bisección"""
        c = (a + b) / 2
        if self.func(a) * self.func(c) < 0:
            return a, c
        else:
            return c, b
    
    def solve(self):
        """
        Algoritmo híbrido con criterios de robustez:
        1. Intentar Halley si es seguro y la nueva iteración está en [a,b]
        2. Si no, usar bisección
        3. Actualizar intervalo después de cada paso
        """
        a, b = self.a, self.b
        iteration = 0
        halley_steps = 0
        bisection_steps = 0
        
        print("MÉTODO HÍBRIDO: HALLEY + BISECCIÓN")
        print("="*50)
        
        while iteration < self.max_iter and (b - a) > self.tol:
            iteration += 1
            c = (a + b) / 2  # Punto medio actual
            
            # Criterio 1: Intentar Halley desde el punto medio
            use_halley = False
            if self.is_halley_safe(c):
                try:
                    x_halley = self.halley_step(c)
                    # Verificar si la nueva iteración está en el intervalo
                    if a <= x_halley <= b:
                        # Verificar si Halley mejora significativamente
                        if abs(self.func(x_halley)) < abs(self.func(c)):
                            c = x_halley
                            use_halley = True
                            halley_steps += 1
                except:
                    pass
            
            # Si no usamos Halley, usar bisección
            if not use_halley:
                bisection_steps += 1
            
            # Actualizar intervalo usando bisección
            if self.func(a) * self.func(c) < 0:
                b = c
            else:
                a = c
            
            # Log de la iteración
            method_used = "Halley" if use_halley else "Bisección"
            self.iterations_log.append({
                'iteration': iteration,
                'method': method_used,
                'x': c,
                'f_x': self.func(c),
                'interval_size': b - a
            })
            
            print(f"Iter {iteration:2d}: {method_used:9s} x={c:.8f}, f(x)={self.func(c):.2e}, |b-a|={b-a:.2e}")
            
            # Criterio de convergencia
            if abs(self.func(c)) < self.tol:
                break
        
        print(f"\nResultados:")
        print(f"Pasos de Halley: {halley_steps}")
        print(f"Pasos de Bisección: {bisection_steps}")
        print(f"Total de iteraciones: {iteration}")
        
        return c, iteration, halley_steps, bisection_steps

def compare_methods(func, a, b, x0_halley):
    """Compara el método híbrido con Halley puro y bisección pura"""
    
    print("COMPARACIÓN DE MÉTODOS")
    print("="*60)
    
    # Método híbrido
    start_time = time.time()
    hybrid = HybridRootFinder(func, a, b)
    root_hybrid, iter_hybrid, halley_steps, bisection_steps = hybrid.solve()
    time_hybrid = time.time() - start_time
    
    print(f"\n1. MÉTODO HÍBRIDO:")
    print(f"   Raíz: {root_hybrid:.10f}")
    print(f"   Iteraciones: {iter_hybrid}")
    print(f"   Tiempo: {time_hybrid:.6f} s")
    print(f"   f(raíz): {func(root_hybrid):.2e}")
    
    # Halley puro (si es posible)
    print(f"\n2. HALLEY PURO:")
    try:
        start_time = time.time()
        
        x = x0_halley
        iter_halley = 0
        for i in range(100):
            f_x = func(x)
            f_prime = numerical_derivative(func, x, order=1)
            f_double_prime = numerical_derivative(func, x, order=2)
            
            denominator = 2 * f_prime**2 - f_x * f_double_prime
            if abs(denominator) < 1e-15:
                print("   FALLÓ: División por cero")
                break
                
            x_new = x - (2 * f_x * f_prime) / denominator
            iter_halley = i + 1
            
            if abs(x_new - x) < 1e-10:
                break
            x = x_new
        
        time_halley = time.time() - start_time
        print(f"   Raíz: {x:.10f}")
        print(f"   Iteraciones: {iter_halley}")
        print(f"   Tiempo: {time_halley:.6f} s")
        print(f"   f(raíz): {func(x):.2e}")
        
    except Exception as e:
        print(f"   FALLÓ: {e}")
    
    # Bisección pura
    print(f"\n3. BISECCIÓN PURA:")
    start_time = time.time()
    
    a_bis, b_bis = a, b
    iter_bisection = 0
    for i in range(100):
        c = (a_bis + b_bis) / 2
        iter_bisection = i + 1
        
        if abs(b_bis - a_bis) < 1e-10:
            break
            
        if func(a_bis) * func(c) < 0:
            b_bis = c
        else:
            a_bis = c
    
    time_bisection = time.time() - start_time
    root_bisection = (a_bis + b_bis) / 2
    
    print(f"   Raíz: {root_bisection:.10f}")
    print(f"   Iteraciones: {iter_bisection}")
    print(f"   Tiempo: {time_bisection:.6f} s")
    print(f"   f(raíz): {func(root_bisection):.2e}")

# Función de prueba
def test_function(x):
    return x**3 - 2*x - 5

# Prueba del método híbrido
print("PRUEBA CON f(x) = x³ - 2x - 5 en [1, 3]")
compare_methods(test_function, 1, 3, 2.0)

# Visualización
x_plot = np.linspace(0.5, 3.5, 1000)
y_plot = [test_function(x) for x in x_plot]

plt.figure(figsize=(12, 8))
plt.plot(x_plot, y_plot, 'b-', linewidth=2, label='f(x) = x³ - 2x - 5')
plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
plt.axvline(x=1, color='g', linestyle=':', alpha=0.7, label='Intervalo inicial')
plt.axvline(x=3, color='g', linestyle=':', alpha=0.7)

# Encontrar y marcar la raíz
hybrid = HybridRootFinder(test_function, 1, 3)
root, _, _, _ = hybrid.solve()
plt.plot(root, 0, 'ro', markersize=10, label=f'Raíz ≈ {root:.6f}')

plt.xlabel('x', fontsize=12)
plt.ylabel('f(x)', fontsize=12)
plt.title('Método Híbrido: Halley + Bisección', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\nCRITERIOS DE ROBUSTEZ IMPLEMENTADOS:")
print("1. Verificación de seguridad para Halley (derivadas no nulas)")
print("2. Verificación de que la iteración de Halley esté en el intervalo")
print("3. Comparación de mejora antes de aceptar paso de Halley")
print("4. Fallback automático a bisección si Halley falla")
print("5. Actualización consistente del intervalo de búsqueda")