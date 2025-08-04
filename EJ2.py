import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import pandas as pd

class VanDerWaalsGas:
    """
    Clase para trabajar con la ecuación de Van der Waals
    (P + a/V²)(V - b) = RT
    """
    
    def __init__(self, substance="CO2"):
        """
        Constantes de Van der Waals para diferentes sustancias
        a: atm·L²/mol² 
        b: L/mol
        """
        self.constants = {
            "CO2": {"a": 3.640, "b": 0.04267},  # Dióxido de carbono
            "H2O": {"a": 0.5537, "b": 0.03049}, # Agua
            "N2": {"a": 1.390, "b": 0.03913},   # Nitrógeno
            "O2": {"a": 1.360, "b": 0.03183}    # Oxígeno
        }
        
        self.substance = substance
        self.a = self.constants[substance]["a"]
        self.b = self.constants[substance]["b"]
        self.R = 0.08206  # Constante de gases L·atm/(mol·K)
        
        print(f"SUSTANCIA: {substance}")
        print(f"Constante a = {self.a} atm·L²/mol²")
        print(f"Constante b = {self.b} L/mol")
        print(f"R = {self.R} L·atm/(mol·K)")
    
    def ideal_gas_volume(self, P, T):
        """Calcula volumen usando ley de gases ideales: V = RT/P"""
        return self.R * T / P
    
    def van_der_waals_equation(self, V, P, T):
        """
        Ecuación de Van der Waals rearreglada para encontrar raíces:
        f(V) = (P + a/V²)(V - b) - RT = 0
        """
        if V <= 0:
            return float('inf')
        
        return (P + self.a / V**2) * (V - self.b) - self.R * T
    
    def numerical_derivative(self, func, x, h=1e-8):
        """Calcula la derivada numérica usando diferencias centrales"""
        return (func(x + h) - func(x - h)) / (2 * h)
    
    def numerical_second_derivative(self, func, x, h=1e-6):
        """Calcula la segunda derivada numérica"""
        return (func(x + h) - 2*func(x) + func(x - h)) / (h**2)
    
    def solve_volume_halley(self, P, T, V0=None, tol=1e-10, max_iter=50):
        """Resuelve volumen usando método de Halley"""
        if V0 is None:
            V0 = self.ideal_gas_volume(P, T)  # Estimación inicial
        
        def f(V):
            return self.van_der_waals_equation(V, P, T)
        
        # Método de Halley
        V = V0
        iterations = []
        
        for i in range(max_iter):
            f_V = f(V)
            f_prime = self.numerical_derivative(f, V)
            f_double_prime = self.numerical_second_derivative(f, V)
            
            # Verificar condiciones
            denominator = 2 * f_prime**2 - f_V * f_double_prime
            if abs(denominator) < 1e-15:
                print(f"Advertencia: denominador muy pequeño en iteración {i+1}")
                break
            
            V_new = V - (2 * f_V * f_prime) / denominator
            error = abs(V_new - V)
            
            iterations.append({
                'iteration': i+1,
                'V': V_new,
                'f(V)': f_V,
                'error': error
            })
            
            if error < tol:
                return V_new, iterations
            
            V = V_new
        
        return V, iterations
    
    def solve_volume_hybrid(self, P, T, V_min=None, V_max=None, tol=1e-10):
        """Resuelve volumen usando método híbrido"""
        if V_min is None:
            V_min = self.b + 0.001  # Ligeramente mayor que b
        if V_max is None:
            V_max = 10 * self.ideal_gas_volume(P, T)  # 10 veces el volumen ideal
        
        def f(V):
            return self.van_der_waals_equation(V, P, T)
        
        # Verificar cambio de signo
        if f(V_min) * f(V_max) >= 0:
            # Buscar un intervalo válido
            V_test = np.linspace(V_min, V_max, 100)
            for i in range(len(V_test)-1):
                if f(V_test[i]) * f(V_test[i+1]) < 0:
                    V_min, V_max = V_test[i], V_test[i+1]
                    break
            else:
                raise ValueError("No se encontró cambio de signo en el intervalo")
        
        # Usar brentq de scipy
        try:
            V_solution = brentq(f, V_min, V_max, xtol=tol)
            return V_solution
        except:
            # Implementación simple de bisección como respaldo
            a, b = V_min, V_max
            for i in range(100):
                c = (a + b) / 2
                if abs(b - a) < tol:
                    break
                if f(a) * f(c) < 0:
                    b = c
                else:
                    a = c
            return c

def analyze_co2_conditions():
    """Analiza las condiciones del CO₂ en el laboratorio"""
    
    co2 = VanDerWaalsGas("CO2")
    
    print("\n" + "="*60)
    print("ANÁLISIS DEL CO₂ EN CONDICIONES EXTREMAS")
    print("="*60)
    
    # Condiciones del problema
    T = 200  # K
    P1 = 5.0  # MPa = 50 atm (1 MPa = 9.87 atm)
    P1_atm = P1 * 9.87
    
    P2 = 0.5  # MPa = 4.935 atm
    P2_atm = P2 * 9.87
    
    print(f"Temperatura: {T} K")
    print(f"Presión 1: {P1} MPa = {P1_atm:.1f} atm")
    print(f"Presión 2: {P2} MPa = {P2_atm:.1f} atm")
    
    # Parte 2a: P = 5 MPa
    print(f"\n2a) CONDICIÓN 1: P = {P1} MPa")
    print("-" * 40)
    
    # Volumen ideal
    V_ideal_1 = co2.ideal_gas_volume(P1_atm, T)
    print(f"Volumen ideal: {V_ideal_1:.6f} L/mol")
    
    # Volumen real con Van der Waals (método de Halley)
    V_real_1, iterations_1 = co2.solve_volume_halley(P1_atm, T)
    print(f"Volumen real (Halley): {V_real_1:.6f} L/mol")
    print(f"Diferencia: {((V_real_1 - V_ideal_1)/V_ideal_1)*100:.2f}%")
    
    # Mostrar iteraciones
    print("\nIteraciones del método de Halley:")
    for it in iterations_1[-5:]:  # Últimas 5 iteraciones
        print(f"  Iter {it['iteration']:2d}: V = {it['V']:.8f}, error = {it['error']:.2e}")
    
    # Parte 2b: P = 0.5 MPa con diferentes condiciones iniciales
    print(f"\n2b) CONDICIÓN 2: P = {P2} MPa")
    print("-" * 40)
    
    # Volumen ideal
    V_ideal_2 = co2.ideal_gas_volume(P2_atm, T)
    print(f"Volumen ideal: {V_ideal_2:.6f} L/mol")
    
    # Diferentes condiciones iniciales para Halley
    initial_conditions = [
        V_ideal_2,           # Estimación ideal
        V_ideal_2 * 0.5,     # 50% del ideal
        V_ideal_2 * 1.5,     # 150% del ideal
        V_ideal_2 * 2.0      # 200% del ideal
    ]
    
    print("\nComparación con diferentes condiciones iniciales:")
    results = []
    
    for i, V0 in enumerate(initial_conditions):
        try:
            V_result, iters = co2.solve_volume_halley(P2_atm, T, V0)
            n_iters = len(iters)
            
            results.append({
                'V0': V0,
                'V_final': V_result,
                'iterations': n_iters,
                'converged': True
            })
            
            print(f"  V₀ = {V0:.4f}: V_final = {V_result:.6f}, {n_iters} iteraciones")
            
        except Exception as e:
            results.append({
                'V0': V0,
                'V_final': None,
                'iterations': None,
                'converged': False
            })
            print(f"  V₀ = {V0:.4f}: FALLÓ - {e}")
    
    # Método híbrido para comparar
    print(f"\nMétodo híbrido:")
    try:
        V_hybrid = co2.solve_volume_hybrid(P2_atm, T)
        print(f"  Volumen (híbrido): {V_hybrid:.6f} L/mol")
        print(f"  Diferencia con ideal: {((V_hybrid - V_ideal_2)/V_ideal_2)*100:.2f}%")
    except Exception as e:
        print(f"  FALLÓ: {e}")
    
    return {
        'condition_1': {'P': P1_atm, 'V_ideal': V_ideal_1, 'V_real': V_real_1},
        'condition_2': {'P': P2_atm, 'V_ideal': V_ideal_2, 'results': results}
    }

def plot_van_der_waals_analysis():
    """Visualiza el análisis de Van der Waals"""
    co2 = VanDerWaalsGas("CO2")
    
    # Condiciones
    T = 200  # K
    P_range = np.logspace(-1, 2, 100)  # 0.1 a 100 atm
    
    V_ideal = []
    V_real = []
    
    for P in P_range:
        # Volumen ideal
        V_i = co2.ideal_gas_volume(P, T)
        V_ideal.append(V_i)
        
        # Volumen real
        try:
            V_r = co2.solve_volume_hybrid(P, T)
            V_real.append(V_r)
        except:
            V_real.append(np.nan)
    
    # Gráficos
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Gráfico 1: Volumen vs Presión
    ax1.loglog(P_range, V_ideal, 'b--', label='Gas ideal: V = RT/P', linewidth=2)
    ax1.loglog(P_range, V_real, 'r-', label='Van der Waals', linewidth=2)
    ax1.axvline(x=5*9.87, color='g', linestyle=':', alpha=0.7, label='P = 5 MPa')
    ax1.axvline(x=0.5*9.87, color='orange', linestyle=':', alpha=0.7, label='P = 0.5 MPa')
    ax1.set_xlabel('Presión (atm)')
    ax1.set_ylabel('Volumen molar (L/mol)')
    ax1.set_title(f'CO₂ a {T} K: Comparación de modelos')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Diferencia porcentual
    diff_percent = [(vr - vi)/vi * 100 for vi, vr in zip(V_ideal, V_real) if not np.isnan(vr)]
    P_valid = [p for p, vr in zip(P_range, V_real) if not np.isnan(vr)]
    
    ax2.semilogx(P_valid, diff_percent, 'g-', linewidth=2)
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax2.axvline(x=5*9.87, color='g', linestyle=':', alpha=0.7, label='P = 5 MPa')
    ax2.axvline(x=0.5*9.87, color='orange', linestyle=':', alpha=0.7, label='P = 0.5 MPa')
    ax2.set_xlabel('Presión (atm)')
    ax2.set_ylabel('Diferencia % [(V_real - V_ideal)/V_ideal × 100]')
    ax2.set_title('Desviación del comportamiento ideal')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def theoretical_explanation():
    """Explica las correcciones de Van der Waals"""
    print("\n" + "="*60)
    print("EXPLICACIÓN TEÓRICA: ECUACIÓN DE VAN DER WAALS")
    print("="*60)
    
    print("CORRECCIONES AL MODELO DE GAS IDEAL:")
    print("\n1. VOLUMEN FINITO DE LAS MOLÉCULAS (parámetro 'b'):")
    print("   - Las moléculas ocupan un volumen real")
    print("   - El volumen disponible para movimiento es (V - b)")
    print("   - 'b' es el covolumen (volumen excluido por mol)")
    
    print("\n2. FUERZAS INTERMOLECULARES (parámetro 'a'):")
    print("   - Fuerzas atractivas entre moléculas")
    print("   - Reducen la presión efectiva del gas")
    print("   - Corrección: P_efectiva = P_medida + a/V²")
    
    print("\nECUACIÓN RESULTANTE:")
    print("   (P + a/V²)(V - b) = RT")
    
    print("\nPARA CO₂:")
    co2 = VanDerWaalsGas("CO2")
    print(f"   a = {co2.a} atm·L²/mol² (fuerzas intermoleculares moderadas)")
    print(f"   b = {co2.b} L/mol (volumen molecular)")
    
    print("\nIMPLICACIONES:")
    print("   - A altas presiones: efecto 'b' domina → V_real > V_ideal")
    print("   - A bajas presiones: efecto 'a' domina → V_real < V_ideal")
    print("   - Punto de inversión donde ambos efectos se equilibran")

# Ejecutar análisis completo
if __name__ == "__main__":
    theoretical_explanation()
    results = analyze_co2_conditions()
    plot_van_der_waals_analysis()
    
    print("\n" + "="*60)
    print("CONCLUSIONES DEL ANÁLISIS")
    print("="*60)
    
    # Extraer resultados
    P1_data = results['condition_1']
    P2_data = results['condition_2']
    
    print(f"\n1. CONDICIÓN DE ALTA PRESIÓN (5 MPa = {P1_data['P']:.1f} atm):")
    deviation_1 = ((P1_data['V_real'] - P1_data['V_ideal'])/P1_data['V_ideal'])*100
    print(f"   - Volumen ideal: {P1_data['V_ideal']:.6f} L/mol")
    print(f"   - Volumen real: {P1_data['V_real']:.6f} L/mol")
    print(f"   - Desviación: {deviation_1:+.2f}%")
    print(f"   - Interpretación: El volumen real es {'mayor' if deviation_1 > 0 else 'menor'}")
    print(f"     debido al {'volumen finito' if deviation_1 > 0 else 'efecto atractivo'}")
    
    print(f"\n2. CONDICIÓN DE PRESIÓN MODERADA (0.5 MPa = {P2_data['P']:.1f} atm):")
    print("   - Convergencia con diferentes condiciones iniciales:")
    for i, result in enumerate(P2_data['results']):
        if result['converged']:
            print(f"     V₀ = {result['V0']:.4f} → V = {result['V_final']:.6f} ({result['iterations']} iter)")
        else:
            print(f"     V₀ = {result['V0']:.4f} → FALLÓ")
    
    print(f"\n3. ROBUSTEZ DE LOS MÉTODOS:")
    print("   - Método de Halley: Rápida convergencia con buena estimación inicial")
    print("   - Método híbrido: Más robusto, garantiza convergencia en intervalo válido")
    print("   - Recomendación: Usar híbrido para aplicaciones críticas")
    
    print(f"\n4. RELEVANCIA FÍSICA:")
    print("   - A 5 MPa: Desviaciones significativas del comportamiento ideal")
    print("   - Necesario usar ecuaciones de estado más precisas")
    print("   - Importante para procesos supercríticos y alta presión")