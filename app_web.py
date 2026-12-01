import re
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Configuración de la página
st.set_page_config(page_title="Métodos Numéricos", layout="wide")
st.title("Calculadora de Métodos Numéricos")

tab1, tab2, tab3 = st.tabs(
    ["Sistemas Directos", "Métodos Iterativos", "Búsqueda de Raíces"]
)


# =====================================================================
# FUNCIONES AUXILIARES (LaTeX y Traductor de Calculadora)
# =====================================================================
def matrix_to_latex(mat):
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    lines = []
    for row in mat:
        lines.append(" & ".join([f"{val:.3f}" for val in row]))
    return "\\begin{bmatrix} " + " \\\\ ".join(lines) + " \\end{bmatrix}"


def limpiar_formula(expr):
    """Convierte escritura de calculadora tradicional a sintaxis de Python"""
    expr = expr.replace("^", "**")
    expr = re.sub(r"\bsen\b", "sin", expr)
    expr = expr.replace("÷", "/").replace("×", "*")

    # Multiplicación implícita:
    # 1) Número seguido de letra o paréntesis: 2x -> 2*x, 3(x+1) -> 3*(x+1)
    expr = re.sub(r"(\d)([a-zA-Z\(])", r"\1*\2", expr)
    # 2) Paréntesis cerrado seguido de paréntesis abierto, número o letra: (x+1)(x-1) -> (x+1)*(x-1)
    expr = re.sub(r"(\))([0-9a-zA-Z\(])", r"\1*\2", expr)
    # 3) Variable 'x' o 'e' seguida de paréntesis abierto: x(x+1) -> x*(x+1)
    expr = re.sub(r"\b([xe])(\()", r"\1*\2", expr)

    return expr


def evaluar(x_num, form):
    form_limpia = limpiar_formula(form)
    entorno = {
        "x": x_num,
        "np": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "log": np.log10,
        "ln": np.log,
        "e": np.e,
        "pi": np.pi,
    }
    return eval(form_limpia, {"__builtins__": {}}, entorno)


# =====================================================================
# PESTAÑA 1: SISTEMAS DIRECTOS (Cramer, Gauss, Gauss-Jordan, LU)
# =====================================================================
with tab1:
    st.header("Resolución de Sistemas de Ecuaciones")

    metodo_sel = st.radio(
        "Selecciona el método a utilizar:",
        ["Cramer", "Gauss", "Gauss-Jordan", "Factorización LU"],
        horizontal=True,
    )

    n = st.number_input(
        "Selecciona el tamaño de la matriz (n):",
        min_value=2,
        max_value=6,
        value=3,
        step=1,
    )

    st.write(
        "Ingresa los coeficientes de la Matriz A y los resultados del Vector B:"
    )

    matriz_A = []
    vector_B = []

    for i in range(n):
        cols = st.columns(n + 2)
        fila = []
        for j in range(n):
            def_val = 10.0 if i == j else float(i + j + 1)
            val = cols[j].number_input(
                f"A[{i+1},{j+1}]",
                value=def_val,
                key=f"a_{i}_{j}",
                label_visibility="collapsed",
            )
            fila.append(val)
        matriz_A.append(fila)
        cols[n].text(" | ")
        b_val = cols[n + 1].number_input(
            f"B[{i+1}]",
            value=float(15 + i * 5),
            key=f"b_{i}",
            label_visibility="collapsed",
        )
        vector_B.append(b_val)

    A = np.array(matriz_A, dtype=float)
    B = np.array(vector_B, dtype=float)

    if st.button("Resolver Sistema Directo"):
        if metodo_sel == "Cramer":
            st.subheader("👨‍🏫 Fundamento Matemático: Regla de Cramer")
            st.info(
                "La Regla de Cramer divide el determinante de matrices modificadas (reemplazando la columna $i$ por el vector $B$) entre el determinante principal $\det(A)$."
            )
            st.latex(r"x_i = \frac{\det(A_i)}{\det(A)}")

            det_A = np.linalg.det(A)
            st.markdown(
                "**1. Matriz original y Determinante Principal ($\det(A)$):**"
            )
            st.latex(
                f"A = {matrix_to_latex(A)} \\implies \det(A) = {det_A:.4f}"
            )

            if abs(det_A) < 1e-9:
                st.error(
                    "El determinante es 0. El sistema no tiene solución única."
                )
            else:
                soluciones_cramer = []
                for i in range(n):
                    A_mod = A.copy()
                    A_mod[:, i] = B
                    det_i = np.linalg.det(A_mod)
                    x_i = det_i / det_A
                    soluciones_cramer.append(x_i)

                    st.markdown(
                        f"$\circ \quad$ **Cálculo de $x_{i+1}$**: Sustituyendo columna {i+1} por $B$:"
                    )
                    st.latex(
                        f"A_{{{i+1}}} = {matrix_to_latex(A_mod)} \\implies \det(A_{{{i+1}}}) = {det_i:.4f}"
                    )
                    st.latex(
                        f"x_{{{i+1}}} = \\frac{{{det_i:.4f}}}{{{det_A:.4f}}} = \mathbf{{{x_i:.4f}}}"
                    )
                    st.divider()

                st.success("🎉 Solución final del sistema:")
                res_str = ", \ ".join(
                    [f"x_{i+1} = {soluciones_cramer[i]:.4f}" for i in range(n)]
                )
                st.markdown(f"${res_str}$")

        elif metodo_sel == "Gauss":
            st.subheader("👨‍🏫 Fundamento Matemático: Eliminación Gaussiana")
            Ab = np.column_stack((A, B))
            st.write("**1. Matriz Aumentada inicial $[A | B]$:**")
            st.latex(matrix_to_latex(Ab))

            st.write("**2. Proceso de Triangulación:**")
            for i in range(n):
                for j in range(i + 1, n):
                    if Ab[i, i] == 0:
                        st.error("Se encontró un 0 en el pivote.")
                        st.stop()
                    factor = Ab[j, i] / Ab[i, i]
                    Ab[j] = Ab[j] - factor * Ab[i]
                    st.text(f"F{j+1} = F{j+1} - ({factor:.4f}) * F{i+1}")

            st.write("**Matriz Triangulada final:**")
            st.latex(matrix_to_latex(Ab))

            x_gauss = np.zeros(n)
            for i in range(n - 1, -1, -1):
                suma = sum(Ab[i, j] * x_gauss[j] for j in range(i + 1, n))
                x_gauss[i] = (Ab[i, n] - suma) / Ab[i, i]

            st.success("🎉 Solución final del sistema:")
            res_str = ", \ ".join(
                [f"x_{i+1} = {x_gauss[i]:.4f}" for i in range(n)]
            )
            st.markdown(f"${res_str}$")

        elif metodo_sel == "Gauss-Jordan":
            st.subheader("👨‍🏫 Fundamento Matemático: Gauss-Jordan")
            Ab = np.column_stack((A, B)).astype(float)
            st.write("**1. Matriz Aumentada inicial $[A | B]$:**")
            st.latex(matrix_to_latex(Ab))

            st.write("**2. Proceso de Eliminación completa:**")
            for i in range(n):
                pivote = Ab[i, i]
                if pivote == 0:
                    st.error("Se encontró un 0 en el pivote.")
                    st.stop()
                Ab[i] = Ab[i] / pivote
                st.text(f"F{i+1} = F{i+1} / {pivote:.4f}")
                for j in range(n):
                    if i != j:
                        factor = Ab[j, i]
                        Ab[j] = Ab[j] - factor * Ab[i]
                        st.text(f"F{j+1} = F{j+1} - ({factor:.4f}) * F{i+1}")

            st.write("**Matriz Reducida final $[I | X]$:**")
            st.latex(matrix_to_latex(Ab))

            st.success("🎉 Solución final del sistema:")
            res_str = ", \ ".join(
                [f"x_{i+1} = {Ab[i, n]:.4f}" for i in range(n)]
            )
            st.markdown(f"${res_str}$")

        elif metodo_sel == "Factorización LU":
            st.subheader("👨‍🏫 Fundamento Matemático: Factorización LU")
            st.latex(r"A = L \cdot U \quad \implies \quad Ly = B, \quad Ux = y")
            L = np.eye(n)
            U = A.copy()

            for i in range(n):
                for j in range(i + 1, n):
                    if U[i, i] == 0:
                        st.error("División por cero en el pivote.")
                        st.stop()
                    factor = U[j, i] / U[i, i]
                    st.latex(
                        f"m_{{{j+1},{i+1}}} = \\frac{{{U[j,i]:.3f}}}{{{U[i,i]:.3f}}} = {factor:.4f}"
                    )
                    L[j, i] = factor
                    U[j] = U[j] - factor * U[i]

            col_l, col_u = st.columns(2)
            with col_l:
                st.markdown("**Matriz $L$:**")
                st.latex(matrix_to_latex(L))
            with col_u:
                st.markdown("**Matriz $U$:**")
                st.latex(matrix_to_latex(U))

            y = np.linalg.solve(L, B)
            x = np.linalg.solve(U, y)

            st.success("🎉 Solución final del sistema:")
            res_str = ", \ ".join([f"x_{i+1} = {x[i]:.4f}" for i in range(n)])
            st.markdown(f"${res_str}$")


# =====================================================================
# PESTAÑA 2: MÉTODOS ITERATIVOS (Jacobi y Gauss-Seidel)
# =====================================================================
with tab2:
    st.header("Métodos Iterativos (Sistemas Lineales)")

    op_iter = st.radio(
        "Selecciona el método a utilizar:",
        ["Jacobi", "Gauss-Seidel"],
        horizontal=True,
    )

    col_n, col_tol, col_max = st.columns(3)
    n_iter = col_n.number_input(
        "Tamaño de la matriz (n):", min_value=2, max_value=5, value=3, key="n_it"
    )
    tol = col_tol.number_input("Tolerancia:", value=0.0001, format="%.5f")
    max_iter = col_max.number_input("Máximo de Iteraciones:", value=30, step=1)

    st.write("Ingresa los datos:")
    mat_ai = []
    vec_bi = []
    for i in range(n_iter):
        cols = st.columns(n_iter + 2)
        fila = []
        for j in range(n_iter):
            def_val = 10.0 if i == j else float(i + j + 1)
            val = cols[j].number_input(
                f"AI[{i+1},{j+1}]",
                value=def_val,
                key=f"ai_{i}_{j}",
                label_visibility="collapsed",
            )
            fila.append(val)
        mat_ai.append(fila)
        cols[n_iter].text(" | ")
        b_val = cols[n_iter + 1].number_input(
            f"BI[{i+1}]",
            value=float(15 + i * 5),
            key=f"bi_{i}",
            label_visibility="collapsed",
        )
        vec_bi.append(b_val)

    A_i = np.array(mat_ai)
    B_i = np.array(vec_bi)

    if st.button("Ejecutar Iteraciones"):
        st.subheader(f"👨‍🏫 Fundamento Matemático: {op_iter}")
        if op_iter == "Jacobi":
            st.latex(
                r"x_i^{(k+1)} = \frac{1}{a_{ii}} \left( b_i - \sum_{j \neq i} a_{ij} x_j^{(k)} \right)"
            )
        else:
            st.latex(
                r"x_i^{(k+1)} = \frac{1}{a_{ii}} \left( b_i - \sum_{j=1}^{i-1} a_{ij} x_j^{(k+1)} - \sum_{j=i+1}^{n} a_{ij} x_j^{(k)} \right)"
            )

        x = np.zeros(n_iter)
        x_old = np.zeros(n_iter)

        for k in range(int(max_iter)):
            st.markdown(f"### Iteración {k+1} ($k = {k}$)")

            if op_iter == "Jacobi":
                x_new = np.zeros(n_iter)
                for i in range(n_iter):
                    usando_str = " \text{ y } ".join(
                        [
                            f"x_{j+1} = {x_old[j]:.3f}"
                            for j in range(n_iter)
                            if j != i
                        ]
                    )
                    st.markdown(
                        f"$\circ \quad$ **Cálculo de $x_{i+1}^{({k+1})}$**: Usando ${usando_str}$"
                    )

                    suma = sum(
                        A_i[i, j] * x_old[j] for j in range(n_iter) if j != i
                    )
                    x_new[i] = (B_i[i] - suma) / A_i[i, i]

                    terms = [f"{B_i[i]:.3f}"]
                    for j in range(n_iter):
                        if j != i:
                            val_sub = A_i[i, j] * x_old[j]
                            terms.append(
                                f"+ {abs(val_sub):.3f}"
                                if val_sub < 0
                                else f"- {abs(val_sub):.3f}"
                            )
                    st.latex(
                        f"x_{{{i+1}}}^{({k+1})} = \\frac{{{' '.join(terms)}}}{{{A_i[i,i]:.3f}}} = \\frac{{{B_i[i] - suma:.3f}}}{{{A_i[i,i]:.3f}}} = \mathbf{{{x_new[i]:.3f}}}"
                    )

                error = np.max(np.abs(x_new - x_old))
                res_str = ", \ ".join(
                    [f"x_{i+1} = {x_new[i]:.3f}" for i in range(n_iter)]
                )
                st.markdown(
                    f"Resultados al final de la Iteración {k+1}: ${res_str}$."
                )
                st.caption(f"Error calculado: {error:.6f}")
                st.divider()

                if error < tol:
                    st.success(
                        f"🎉 ¡Convergencia lograda en la iteración {k+1}!"
                    )
                    break
                x_old = x_new.copy()

            else:  # Gauss-Seidel
                for i in range(n_iter):
                    usando_str = " \text{ y } ".join(
                        [
                            f"x_{j+1} = {(x[j] if j < i else x_old[j]):.3f}"
                            for j in range(n_iter)
                            if j != i
                        ]
                    )
                    st.markdown(
                        f"$\circ \quad$ **Cálculo de $x_{i+1}^{({k+1})}$**: Usando ${usando_str}$"
                    )

                    suma = sum(
                        A_i[i, j] * (x[j] if j < i else x_old[j])
                        for j in range(n_iter)
                        if j != i
                    )
                    x_new_val = (B_i[i] - suma) / A_i[i, i]

                    terms = [f"{B_i[i]:.3f}"]
                    for j in range(n_iter):
                        if j != i:
                            val_sub = A_i[i, j] * (x[j] if j < i else x_old[j])
                            terms.append(
                                f"+ {abs(val_sub):.3f}"
                                if val_sub < 0
                                else f"- {abs(val_sub):.3f}"
                            )
                    st.latex(
                        f"x_{{{i+1}}}^{({k+1})} = \\frac{{{' '.join(terms)}}}{{{A_i[i,i]:.3f}}} = \\frac{{{B_i[i] - suma:.3f}}}{{{A_i[i,i]:.3f}}} = \mathbf{{{x_new_val:.3f}}}"
                    )
                    x[i] = x_new_val

                error = np.max(np.abs(x - x_old))
                res_str = ", \ ".join(
                    [f"x_{i+1} = {x[i]:.3f}" for i in range(n_iter)]
                )
                st.markdown(
                    f"Resultados al final de la Iteración {k+1}: ${res_str}$."
                )
                st.caption(f"Error calculado: {error:.6f}")
                st.divider()

                if error < tol:
                    st.success(
                        f"🎉 ¡Convergencia lograda en la iteración {k+1}!"
                    )
                    break
                x_old = x.copy()


# =====================================================================
# PESTAÑA 3: BÚSQUEDA DE RAÍCES (Gráficos Interactivos con Zoom)
# =====================================================================
with tab3:
    st.header("Métodos Numéricos para Búsqueda de Raíces")

    metodo_raiz = st.radio(
        "Selecciona el método a utilizar:",
        ["Bisección", "Falsa Posición", "Newton-Raphson"],
        horizontal=True,
    )

    st.caption(
        "💡 Puedes escribir como en calculadora tradicional: `x^2 - 4`, `sen(x) + 2x - 1`, `2(x-1)(x+3)`, `e^(-x) - x`"
    )
    formula = st.text_input("Ingresa la función f(x):", value="x^2 - 4")

    if metodo_raiz in ["Bisección", "Falsa Posición"]:
        col1, col2, col3, col4 = st.columns(4)
        a_val = col1.number_input("Intervalo a:", value=0.0, format="%.4f")
        b_val = col2.number_input("Intervalo b:", value=3.0, format="%.4f")
        tol_raiz = col3.number_input(
            "Tolerancia % (E_s):", value=1.0, format="%.4f"
        )
        max_iter = col4.number_input("Máx Iteraciones:", value=5, step=1)
    else:
        formula_deriv = st.text_input(
            "Ingresa la derivada f'(x):", value="2x"
        )
        col1, col2, col3 = st.columns(3)
        x0_val = col1.number_input("Valor inicial x0:", value=3.0, format="%.4f")
        tol_raiz = col2.number_input(
            "Tolerancia % (E_s):", value=1.0, format="%.4f"
        )
        max_iter = col3.number_input("Máx Iteraciones:", value=5, step=1)

    if st.button("Ejecutar Método"):
        try:
            # --- Vista General de la Curva Completa (Para que una cuadrática se vea como parábola) ---
            st.subheader("📈 Vista Panorámica de la Función (Haz zoom libremente)")
            if metodo_raiz in ["Bisección", "Falsa Posición"]:
                centro = (a_val + b_val) / 2
                amplitud = max(abs(b_val - a_val) * 2.5, 5.0)
            else:
                centro = x0_val
                amplitud = 6.0

            x_pan = np.linspace(centro - amplitud, centro + amplitud, 400)
            y_pan = [evaluar(pt, formula) for pt in x_pan]

            fig_pan = go.Figure()
            fig_pan.add_trace(
                go.Scatter(
                    x=x_pan,
                    y=y_pan,
                    mode="lines",
                    name=f"f(x) = {formula}",
                    line=dict(color="#4A90E2", width=3),
                )
            )
            fig_pan.add_hline(y=0, line_color="gray", line_width=1)
            fig_pan.add_vline(x=0, line_color="gray", line_width=1)
            fig_pan.update_layout(
                height=320,
                margin=dict(l=20, r=20, t=30, b=20),
                dragmode="zoom",
            )
            st.plotly_chart(fig_pan, use_container_width=True)
            st.divider()

            # ==============================================================
            # BISECCIÓN Y FALSA POSICIÓN
            # ==============================================================
            if metodo_raiz in ["Bisección", "Falsa Posición"]:
                a, b = a_val, b_val
                fa = evaluar(a, formula)
                fb = evaluar(b, formula)

                if fa * fb > 0:
                    st.error(
                        "⚠️ f(a) y f(b) tienen el mismo signo. No se garantiza una raíz en este intervalo."
                    )
                else:
                    st.subheader(
                        f"👨‍🏫 Desarrollo de Iteraciones: {metodo_raiz}"
                    )
                    if metodo_raiz == "Bisección":
                        st.latex(r"c_i = \frac{a_i + b_i}{2}")
                    else:
                        st.latex(
                            r"x_r = \frac{a_i \cdot f(b_i) - b_i \cdot f(a_i)}{f(b_i) - f(a_i)}"
                        )

                    prev_xr = None
                    for k in range(int(max_iter)):
                        i = k + 1
                        fa_old, fb_old = (
                            evaluar(a, formula),
                            evaluar(b, formula),
                        )

                        if metodo_raiz == "Bisección":
                            xr = (a + b) / 2
                        else:
                            xr = (a * fb_old - b * fa_old) / (fb_old - fa_old)

                        fxr = evaluar(xr, formula)
                        ea = (
                            100.0
                            if prev_xr is None
                            else abs((xr - prev_xr) / xr) * 100
                        )

                        st.markdown(f"### Iteración {i} $\quad \therefore i = {i}$")
                        st.markdown(
                            f"**1:** $[a_{i}, b_{i}] = [{a:.6f}, {b:.6f}]$"
                        )
                        st.markdown(
                            f"**2:** $f(a_{i}) = {fa_old:.6f} \quad ; \quad f(b_{i}) = {fb_old:.6f}$"
                        )

                        if metodo_raiz == "Bisección":
                            st.latex(
                                f"c = \\frac{{{a:.6f} + {b:.6f}}}{{2}} = {xr:.6f}"
                            )
                        else:
                            st.latex(
                                f"x_r = \\frac{{({a:.6f})({fb_old:.6f}) - ({b:.6f})({fa_old:.6f})}}{{{fb_old:.6f} - ({fa_old:.6f})}} = {xr:.6f}"
                            )

                        st.markdown(f"**4: Evaluar**")
                        st.markdown(f"$f(x_r) = f({xr:.6f}) = {fxr:.6f}$")

                        prod = fa_old * fxr
                        signo_prod = "\\le 0" if prod <= 0 else "> 0"
                        st.markdown(
                            f"Analizamos: $f(a_i) \cdot f(x_r) = ({fa_old:.6f}) \cdot ({fxr:.6f}) {signo_prod}$"
                        )

                        if prod <= 0:
                            st.markdown(
                                f"$\therefore$ Nuevo intervalo: $[{a:.6f}, {xr:.6f}]$"
                            )
                        else:
                            st.markdown(
                                f"$\therefore$ Nuevo intervalo: $[{xr:.6f}, {b:.6f}]$"
                            )

                        if i > 1:
                            st.markdown(
                                f"**5:** $E_a = \\left| \\frac{{{xr:.6f} - {prev_xr:.6f}}}{{{xr:.6f}}} \\right| \\cdot 100 = {ea:.2f}\\%$"
                            )

                        # Gráfico Interactivo Plotly para la Iteración (Amplio para ver la curvatura)
                        margen = max(abs(b - a) * 1.5, 2.0)
                        x_pts = np.linspace(a - margen, b + margen, 300)
                        y_pts = [evaluar(pt, formula) for pt in x_pts]

                        fig = go.Figure()
                        fig.add_trace(
                            go.Scatter(
                                x=x_pts,
                                y=y_pts,
                                mode="lines",
                                name="f(x)",
                                line=dict(color="#4A90E2", width=2.5),
                            )
                        )
                        fig.add_hline(y=0, line_color="gray", line_width=1)

                        if metodo_raiz == "Falsa Posición":
                            fig.add_trace(
                                go.Scatter(
                                    x=[a, b],
                                    y=[fa_old, fb_old],
                                    mode="lines",
                                    name="Recta Secante",
                                    line=dict(color="#e74c3c", dash="dash"),
                                )
                            )

                        fig.add_trace(
                            go.Scatter(
                                x=[a, b, xr],
                                y=[fa_old, fb_old, fxr],
                                mode="markers+text",
                                name="Puntos",
                                marker=dict(
                                    size=9,
                                    color=["#c0392b", "#27ae60", "#f39c12"],
                                ),
                                text=[
                                    f"a ({a:.2f})",
                                    f"b ({b:.2f})",
                                    f"xr ({xr:.2f})",
                                ],
                                textposition="top center",
                            )
                        )
                        fig.add_vline(
                            x=xr, line_dash="dot", line_color="#f39c12"
                        )
                        fig.update_layout(
                            title=f"Iteración {i} (Arrastra para hacer zoom)",
                            height=300,
                            margin=dict(l=20, r=20, t=40, b=20),
                            dragmode="zoom",
                        )
                        st.plotly_chart(
                            fig, use_container_width=True, key=f"plot_bis_{i}"
                        )
                        st.divider()

                        if (ea <= tol_raiz and i > 1) or abs(fxr) < 1e-9:
                            st.success(
                                f"🎉 Condición cumplida ($E_a = {ea:.2f}\\% \le {tol_raiz}\\%$). Raíz en: {xr:.6f}"
                            )
                            break

                        if prod <= 0:
                            b = xr
                        else:
                            a = xr
                        prev_xr = xr

            # ==============================================================
            # NEWTON-RAPHSON
            # ==============================================================
            elif metodo_raiz == "Newton-Raphson":
                st.subheader(
                    "👨‍🏫 Desarrollo de Iteraciones: Newton-Raphson"
                )
                st.latex(r"x_{i+1} = x_i - \frac{f(x_i)}{f'(x_i)}")

                xi = x0_val
                for k in range(int(max_iter)):
                    i = k + 1
                    f_xi = evaluar(xi, formula)
                    df_xi = evaluar(xi, formula_deriv)

                    if df_xi == 0:
                        st.error(
                            f"La derivada se hace cero en x={xi:.6f}. El método falla."
                        )
                        break

                    xi_next = xi - (f_xi / df_xi)
                    ea = (
                        abs((xi_next - xi) / xi_next) * 100
                        if xi_next != 0
                        else 100.0
                    )

                    st.markdown(f"### Iteración {i}")
                    st.markdown(
                        f"$x_{k} = {xi:.6f} \quad ; \quad f(x_{k}) = {f_xi:.6f} \quad ; \quad f'(x_{k}) = {df_xi:.6f}$"
                    )
                    st.latex(
                        f"x_{k+1} = {xi:.6f} - \\frac{{{f_xi:.6f}}}{{{df_xi:.6f}}} = {xi_next:.6f}"
                    )
                    st.markdown(f"$E_a = {ea:.2f}\\%$")

                    # Gráfico Interactivo con Curvatura Completa y Recta Tangente
                    margen = max(abs(xi_next - xi) * 2.5, 2.5)
                    x_pts = np.linspace(
                        min(xi, xi_next) - margen,
                        max(xi, xi_next) + margen,
                        300,
                    )
                    y_pts = [evaluar(pt, formula) for pt in x_pts]
                    y_tangente = [df_xi * (pt - xi) + f_xi for pt in x_pts]

                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=x_pts,
                            y=y_pts,
                            mode="lines",
                            name="f(x)",
                            line=dict(color="#4A90E2", width=2.5),
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=x_pts,
                            y=y_tangente,
                            mode="lines",
                            name="Recta Tangente",
                            line=dict(color="#e74c3c", dash="dash"),
                        )
                    )
                    fig.add_hline(y=0, line_color="gray", line_width=1)

                    fig.add_trace(
                        go.Scatter(
                            x=[xi, xi_next],
                            y=[f_xi, 0],
                            mode="markers+text",
                            name="Aproximación",
                            marker=dict(size=9, color=["#c0392b", "#f39c12"]),
                            text=[f"x{k} ({xi:.2f})", f"x{k+1} ({xi_next:.2f})"],
                            textposition="top center",
                        )
                    )
                    fig.add_vline(
                        x=xi_next, line_dash="dot", line_color="#f39c12"
                    )
                    fig.update_layout(
                        title=f"Iteración {i} (Arrastra para hacer zoom)",
                        height=300,
                        margin=dict(l=20, r=20, t=40, b=20),
                        dragmode="zoom",
                    )
                    st.plotly_chart(
                        fig, use_container_width=True, key=f"plot_nr_{i}"
                    )
                    st.divider()

                    if ea <= tol_raiz or abs(f_xi) < 1e-9:
                        st.success(
                            f"🎉 Condición cumplida ($E_a = {ea:.2f}\\% \le {tol_raiz}\\%$). Raíz en: {xi_next:.6f}"
                        )
                        break

                    xi = xi_next

        except Exception as ex:
            st.error(
                f"Revisa tu fórmula o los valores de entrada. Detalle técnico: {ex}"
            )