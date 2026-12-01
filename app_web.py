import re
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

st.set_page_config(page_title="Métodos Numéricos", layout="wide")
st.title("Calculadora de Métodos Numéricos")

tab_sel_dir, tab_sel_it, tab_enl, tab_senl, tab_edo = st.tabs([
    "SEL Directos",
    "SEL Iterativos",
    "ENL (Raíces)",
    "SENL",
    "EDO",
])


# =====================================================================
# FUNCIONES AUXILIARES (LaTeX y Traductor de Calculadora)
# =====================================================================
def matrix_to_latex(mat):
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    lines = []
    for row in mat:
        lines.append(" & ".join([f"{val:.4f}" for val in row]))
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
    # 3) Variables o 'e'/'pi' seguidas de paréntesis abierto
    expr = re.sub(r"\b([xye])(\()", r"\1*\2", expr)
    return expr


def entorno_mate(**vars_extra):
    base = {
        "np": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "log": np.log10,
        "ln": np.log,
        "abs": np.abs,
        "e": np.e,
        "pi": np.pi,
    }
    base.update(vars_extra)
    return base


def eval_x(x_num, form):
    return eval(
        limpiar_formula(form), {"__builtins__": {}}, entorno_mate(x=x_num)
    )


def eval_xy(x_num, y_num, form):
    return eval(
        limpiar_formula(form),
        {"__builtins__": {}},
        entorno_mate(x=x_num, y=y_num),
    )

def obtener_derivada_x(formula_str):
    """Intenta obtener f'(x) simbólica en LaTeX y una función evaluable."""
    form_limpia = limpiar_formula(formula_str)
    x_sym = sp.Symbol("x")
    locales = {
        "x": x_sym,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "sqrt": sp.sqrt,
        "log": lambda u: sp.log(u, 10),
        "ln": sp.log,
        "e": sp.E,
        "pi": sp.pi,
    }
    try:
        expr_sym = sp.sympify(form_limpia, locals=locales)
        deriv_sym = sp.diff(expr_sym, x_sym)
        deriv_latex = sp.latex(deriv_sym)
        deriv_fn = sp.lambdify(x_sym, deriv_sym, modules=["numpy"])
        return deriv_latex, deriv_fn
    except Exception:
        # Respaldo numérico (diferencia centrada) si sympy no puede parsear algo
        h = 1e-6
        deriv_fn = lambda val: (eval_x(val + h, formula_str) - eval_x(val - h, formula_str)) / (2 * h)
        return r"\text{Derivada numérica aproximada}", deriv_fn

# =====================================================================
# 1. SEL DIRECTOS
# =====================================================================
with tab_sel_dir:
    st.header("SEL — Sistemas de Ecuaciones Lineales (Métodos Directos)")

    metodo_sel = st.radio(
        "Selecciona el método directo:",
        ["Cramer", "Gauss", "Gauss-Jordan", "Factorización LU"],
        horizontal=True,
    )

    n = st.number_input(
        "Tamaño de la matriz (n):", min_value=2, max_value=6, value=3, step=1
    )
    st.write("Ingresa la Matriz A y el Vector B:")

    matriz_A, vector_B = [], []
    for i in range(n):
        cols = st.columns(n + 2)
        fila = []
        for j in range(n):
            def_val = 10.0 if i == j else float(i + j + 1)
            val = cols[j].number_input(
                f"A[{i+1},{j+1}]",
                value=def_val,
                key=f"dir_a_{i}_{j}",
                label_visibility="collapsed",
            )
            fila.append(val)
        matriz_A.append(fila)
        cols[n].text(" | ")
        b_val = cols[n + 1].number_input(
            f"B[{i+1}]",
            value=float(15 + i * 5),
            key=f"dir_b_{i}",
            label_visibility="collapsed",
        )
        vector_B.append(b_val)

    A = np.array(matriz_A, dtype=float)
    B = np.array(vector_B, dtype=float)

    if st.button("Resolver SEL Directo"):
        if metodo_sel == "Cramer":
            st.subheader("👨‍🏫 Regla de Cramer")
            st.latex(r"x_i = \frac{\det(A_i)}{\det(A)}")
            det_A = np.linalg.det(A)
            st.latex(
                f"A = {matrix_to_latex(A)} \\implies \det(A) = {det_A:.4f}"
            )

            if abs(det_A) < 1e-9:
                st.error(
                    "El determinante es 0. El sistema no tiene solución única."
                )
            else:
                sols = []
                for i in range(n):
                    A_mod = A.copy()
                    A_mod[:, i] = B
                    det_i = np.linalg.det(A_mod)
                    x_i = det_i / det_A
                    sols.append(x_i)
                    st.markdown(f"**Cálculo de $x_{i+1}$:**")
                    st.latex(
                        f"A_{{{i+1}}} = {matrix_to_latex(A_mod)} \\implies \det(A_{{{i+1}}}) = {det_i:.4f}"
                    )
                    st.latex(
                        f"x_{{{i+1}}} = \\frac{{{det_i:.4f}}}{{{det_A:.4f}}} = \mathbf{{{x_i:.4f}}}"
                    )
                    st.divider()
                st.success(
                    "🎉 Solución final: "
                    + ", ".join([f"x_{i+1} = {sols[i]:.4f}" for i in range(n)])
                )

        elif metodo_sel == "Gauss":
            st.subheader("👨‍🏫 Eliminación Gaussiana")
            Ab = np.column_stack((A, B))
            st.latex(matrix_to_latex(Ab))
            for i in range(n):
                for j in range(i + 1, n):
                    if Ab[i, i] == 0:
                        st.error("Pivote cero encontrado.")
                        st.stop()
                    factor = Ab[j, i] / Ab[i, i]
                    Ab[j] = Ab[j] - factor * Ab[i]
                    st.text(f"F{j+1} = F{j+1} - ({factor:.4f}) * F{i+1}")
            st.latex(matrix_to_latex(Ab))

            x_g = np.zeros(n)
            for i in range(n - 1, -1, -1):
                suma = sum(Ab[i, j] * x_g[j] for j in range(i + 1, n))
                x_g[i] = (Ab[i, n] - suma) / Ab[i, i]
            st.success(
                "🎉 Solución final: "
                + ", ".join([f"x_{i+1} = {x_g[i]:.4f}" for i in range(n)])
            )

        elif metodo_sel == "Gauss-Jordan":
            st.subheader("👨‍🏫 Gauss-Jordan")
            Ab = np.column_stack((A, B)).astype(float)
            st.latex(matrix_to_latex(Ab))
            for i in range(n):
                piv = Ab[i, i]
                if piv == 0:
                    st.error("Pivote cero encontrado.")
                    st.stop()
                Ab[i] = Ab[i] / piv
                st.text(f"F{i+1} = F{i+1} / {piv:.4f}")
                for j in range(n):
                    if i != j:
                        factor = Ab[j, i]
                        Ab[j] = Ab[j] - factor * Ab[i]
                        st.text(f"F{j+1} = F{j+1} - ({factor:.4f}) * F{i+1}")
            st.latex(matrix_to_latex(Ab))
            st.success(
                "🎉 Solución final: "
                + ", ".join([f"x_{i+1} = {Ab[i, n]:.4f}" for i in range(n)])
            )

        elif metodo_sel == "Factorización LU":
            st.subheader("👨‍🏫 Factorización LU")
            st.latex(r"A = L \cdot U \quad \implies \quad Ly = B, \quad Ux = y")
            L = np.eye(n)
            U = A.copy()
            for i in range(n):
                for j in range(i + 1, n):
                    if U[i, i] == 0:
                        st.error("Pivote cero en LU.")
                        st.stop()
                    factor = U[j, i] / U[i, i]
                    st.latex(
                        f"m_{{{j+1},{i+1}}} = \\frac{{{U[j,i]:.3f}}}{{{U[i,i]:.3f}}} = {factor:.4f}"
                    )
                    L[j, i] = factor
                    U[j] = U[j] - factor * U[i]

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Matriz $L$:**")
                st.latex(matrix_to_latex(L))
            with c2:
                st.markdown("**Matriz $U$:**")
                st.latex(matrix_to_latex(U))

            y = np.linalg.solve(L, B)
            x = np.linalg.solve(U, y)
            st.latex(f"y = {matrix_to_latex(y)} \quad ; \quad x = {matrix_to_latex(x)}")
            st.success(
                "🎉 Solución final: "
                + ", ".join([f"x_{i+1} = {x[i]:.4f}" for i in range(n)])
            )


# =====================================================================
# 2. SEL ITERATIVOS
# =====================================================================
with tab_sel_it:
    st.header("SEL — Sistemas de Ecuaciones Lineales (Métodos Iterativos)")

    op_iter = st.radio(
        "Selecciona el método iterativo:",
        ["Jacobi", "Gauss-Seidel"],
        horizontal=True,
    )

    col_n, col_tol, col_max = st.columns(3)
    n_iter = col_n.number_input(
        "Tamaño de la matriz (n):", min_value=2, max_value=5, value=3, key="it_n"
    )
    tol = col_tol.number_input("Tolerancia:", value=0.0001, format="%.5f")
    max_iter = col_max.number_input("Máximo de Iteraciones:", value=25, step=1)

    mat_ai, vec_bi = [], []
    for i in range(n_iter):
        cols = st.columns(n_iter + 2)
        fila = []
        for j in range(n_iter):
            def_val = 10.0 if i == j else float(i + j + 1)
            val = cols[j].number_input(
                f"AI[{i+1},{j+1}]",
                value=def_val,
                key=f"it_a_{i}_{j}",
                label_visibility="collapsed",
            )
            fila.append(val)
        mat_ai.append(fila)
        cols[n_iter].text(" | ")
        b_val = cols[n_iter + 1].number_input(
            f"BI[{i+1}]",
            value=float(15 + i * 5),
            key=f"it_b_{i}",
            label_visibility="collapsed",
        )
        vec_bi.append(b_val)

    A_i = np.array(mat_ai, dtype=float)
    B_i = np.array(vec_bi, dtype=float)

    if st.button("Ejecutar Método Iterativo"):
        st.subheader(f"👨‍🏫 Fórmula: {op_iter}")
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
        historial_x = [x_old.copy()]

        for k in range(int(max_iter)):
            st.markdown(f"### Iteración {k+1} ($k = {k}$)")
            if op_iter == "Jacobi":
                x_new = np.zeros(n_iter)
                for i in range(n_iter):
                    usando_str = " \\text{ y } ".join(
                        [
                            f"x_{j+1} = {x_old[j]:.4f}"
                            for j in range(n_iter)
                            if j != i
                        ]
                    )
                    st.markdown(
                        f"$\circ$ **Cálculo de $x_{i+1}^{({k+1})}$** usando ${usando_str}$:"
                    )
                    suma = sum(
                        A_i[i, j] * x_old[j] for j in range(n_iter) if j != i
                    )
                    x_new[i] = (B_i[i] - suma) / A_i[i, i]
                    terms = [f"{B_i[i]:.4f}"]
                    for j in range(n_iter):
                        if j != i:
                            val_sub = A_i[i, j] * x_old[j]
                            terms.append(
                                f"+ {abs(val_sub):.4f}"
                                if val_sub < 0
                                else f"- {abs(val_sub):.4f}"
                            )
                    st.latex(
                        f"x_{{{i+1}}}^{({k+1})} = \\frac{{{' '.join(terms)}}}{{{A_i[i,i]:.4f}}} = \\frac{{{B_i[i] - suma:.4f}}}{{{A_i[i,i]:.4f}}} = \mathbf{{{x_new[i]:.4f}}}"
                    )
                error = np.max(np.abs(x_new - x_old))
                historial_x.append(x_new.copy())
                st.caption(f"Error máximo: {error:.6f}")
                st.divider()
                if error < tol:
                    st.success(f"🎉 Convergencia en iteración {k+1}.")
                    break
                x_old = x_new.copy()
            else:
                for i in range(n_iter):
                    usando_str = " \\text{ y } ".join(
                        [
                            f"x_{j+1} = {(x[j] if j < i else x_old[j]):.4f}"
                            for j in range(n_iter)
                            if j != i
                        ]
                    )
                    st.markdown(
                        f"$\circ$ **Cálculo de $x_{i+1}^{({k+1})}$** usando ${usando_str}$:"
                    )
                    suma = sum(
                        A_i[i, j] * (x[j] if j < i else x_old[j])
                        for j in range(n_iter)
                        if j != i
                    )
                    x_val = (B_i[i] - suma) / A_i[i, i]
                    terms = [f"{B_i[i]:.4f}"]
                    for j in range(n_iter):
                        if j != i:
                            val_sub = A_i[i, j] * (x[j] if j < i else x_old[j])
                            terms.append(
                                f"+ {abs(val_sub):.4f}"
                                if val_sub < 0
                                else f"- {abs(val_sub):.4f}"
                            )
                    st.latex(
                        f"x_{{{i+1}}}^{({k+1})} = \\frac{{{' '.join(terms)}}}{{{A_i[i,i]:.4f}}} = \\frac{{{B_i[i] - suma:.4f}}}{{{A_i[i,i]:.4f}}} = \mathbf{{{x_val:.4f}}}"
                    )
                    x[i] = x_val
                error = np.max(np.abs(x - x_old))
                historial_x.append(x.copy())
                st.caption(f"Error máximo: {error:.6f}")
                st.divider()
                if error < tol:
                    st.success(f"🎉 Convergencia en iteración {k+1}.")
                    break
                x_old = x.copy()

        # Gráfica de convergencia de las variables por iteración
        hist_arr = np.array(historial_x)
        fig_it = go.Figure()
        for idx in range(n_iter):
            fig_it.add_trace(
                go.Scatter(
                    x=list(range(len(hist_arr))),
                    y=hist_arr[:, idx],
                    mode="lines+markers",
                    name=f"x_{idx+1}",
                )
            )
        fig_it.update_layout(
            title="Convergencia de variables por iteración (Zoom disponible)",
            xaxis_title="Iteración (k)",
            yaxis_title="Valor",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
            dragmode="zoom",
        )
        st.plotly_chart(fig_it, use_container_width=True)


# =====================================================================
# 3. ENL — ECUACIONES NO LINEALES (BÚSQUEDA DE RAÍCES)
# =====================================================================
with tab_enl:
    st.header("ENL — Ecuaciones No Lineales (Búsqueda de Raíces)")

    metodo_raiz = st.radio(
        "Selecciona el método para ENL:",
        ["Bisección", "Falsa Posición", "Newton-Raphson"],
        horizontal=True,
    )
    st.caption(
        "💡 Calculadora tradicional: `x^2 - 4`, `sen(x) + 2x - 1`, `2(x-1)(x+3)`, `e^(-x) - x`"
    )
    formula = st.text_input("Función f(x):", value="x^2 - 4", key="enl_f")

    if metodo_raiz in ["Bisección", "Falsa Posición"]:
        c1, c2, c3, c4 = st.columns(4)
        a_val = c1.number_input("Intervalo a:", value=0.0, format="%.4f")
        b_val = c2.number_input("Intervalo b:", value=3.0, format="%.4f")
        tol_raiz = c3.number_input(
            "Tolerancia % (E_s):", value=1.0, format="%.4f", key="enl_tol1"
        )
        max_iter = c4.number_input(
            "Máx Iteraciones:", value=5, step=1, key="enl_max1"
        )
    else:
        formula_deriv = st.text_input("Derivada f'(x):", value="2x", key="enl_df")
        c1, c2, c3 = st.columns(3)
        x0_val = c1.number_input("Valor inicial x0:", value=3.0, format="%.4f")
        tol_raiz = c2.number_input(
            "Tolerancia % (E_s):", value=1.0, format="%.4f", key="enl_tol2"
        )
        max_iter = c3.number_input(
            "Máx Iteraciones:", value=5, step=1, key="enl_max2"
        )

    if st.button("Ejecutar ENL"):
        try:
            centro = (
                (a_val + b_val) / 2
                if metodo_raiz != "Newton-Raphson"
                else x0_val
            )
            amplitud = (
                max(abs(b_val - a_val) * 2.5, 5.0)
                if metodo_raiz != "Newton-Raphson"
                else 6.0
            )
            x_pan = np.linspace(centro - amplitud, centro + amplitud, 400)
            y_pan = [eval_x(pt, formula) for pt in x_pan]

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
                title="Vista Panorámica de la Función (Haz zoom)",
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
                dragmode="zoom",
            )
            st.plotly_chart(fig_pan, use_container_width=True)
            st.divider()

            if metodo_raiz in ["Bisección", "Falsa Posición"]:
                a, b = a_val, b_val
                if eval_x(a, formula) * eval_x(b, formula) > 0:
                    st.error(
                        "⚠️ f(a) y f(b) tienen el mismo signo en el intervalo inicial."
                    )
                else:
                    st.latex(
                        r"c_i = \frac{a_i + b_i}{2}"
                        if metodo_raiz == "Bisección"
                        else r"x_r = \frac{a_i \cdot f(b_i) - b_i \cdot f(a_i)}{f(b_i) - f(a_i)}"
                    )
                    prev_xr = None
                    for k in range(int(max_iter)):
                        i = k + 1
                        fa_old, fb_old = eval_x(a, formula), eval_x(b, formula)
                        xr = (
                            (a + b) / 2
                            if metodo_raiz == "Bisección"
                            else (a * fb_old - b * fa_old) / (fb_old - fa_old)
                        )
                        fxr = eval_x(xr, formula)
                        ea = (
                            100.0
                            if prev_xr is None
                            else abs((xr - prev_xr) / xr) * 100
                        )

                        st.markdown(f"### Iteración {i}")
                        st.markdown(
                            f"$[a_{i}, b_{i}] = [{a:.6f}, {b:.6f}]$ | $f(a_{i}) = {fa_old:.6f}$, $f(b_{i}) = {fb_old:.6f}$"
                        )
                        if metodo_raiz == "Bisección":
                            st.latex(
                                f"c_{i} = \\frac{{{a:.6f} + {b:.6f}}}{{2}} = {xr:.6f}"
                            )
                        else:
                            st.latex(
                                f"x_r = \\frac{{({a:.6f})({fb_old:.6f}) - ({b:.6f})({fa_old:.6f})}}{{{fb_old:.6f} - ({fa_old:.6f})}} = {xr:.6f}"
                            )
                        st.markdown(f"$f(x_r) = {fxr:.6f}$")
                        if i > 1:
                            st.markdown(
                                f"$E_a = \\left| \\frac{{{xr:.6f} - {prev_xr:.6f}}}{{{xr:.6f}}} \\right| \\cdot 100 = {ea:.2f}\\%$"
                            )

                        margen = max(abs(b - a) * 1.5, 2.0)
                        xp = np.linspace(a - margen, b + margen, 300)
                        yp = [eval_x(pt, formula) for pt in xp]
                        fig = go.Figure()
                        fig.add_trace(
                            go.Scatter(
                                x=xp,
                                y=yp,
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
                                    name="Secante",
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
                        fig.update_layout(
                            height=280,
                            margin=dict(l=20, r=20, t=25, b=20),
                            dragmode="zoom",
                        )
                        st.plotly_chart(
                            fig, use_container_width=True, key=f"enl_p_{i}"
                        )
                        st.divider()

                        if (ea <= tol_raiz and i > 1) or abs(fxr) < 1e-9:
                            st.success(
                                f"🎉 Raíz aproximada en x = {xr:.6f} (E_a = {ea:.2f}%)"
                            )
                            break
                        if fa_old * fxr <= 0:
                            b = xr
                        else:
                            a = xr
                        prev_xr = xr

            else:  # Newton-Raphson con derivada automática
                deriv_latex, deriv_fn = obtener_derivada_x(formula)
                st.subheader("👨‍🏫 Desarrollo de Iteraciones: Newton-Raphson")
                st.markdown("**Derivada calculada automáticamente:**")
                st.latex(rf"f'(x) = {deriv_latex}")
                st.latex(r"x_{i+1} = x_i - \frac{f(x_i)}{f'(x_i)}")

                xi = x0_val
                for k in range(int(max_iter)):
                    i = k + 1
                    f_xi = eval_x(xi, formula)
                    df_xi = float(deriv_fn(xi))

                    if df_xi == 0:
                        st.error(f"La derivada se hace cero en x = {xi:.6f}.")
                        break

                    xi_next = xi - f_xi / df_xi
                    ea = abs((xi_next - xi) / xi_next) * 100 if xi_next != 0 else 100.0

                    st.markdown(f"### Iteración {i}")
                    st.markdown(
                        f"$x_{k} = {xi:.6f}$, $f(x_{k}) = {f_xi:.6f}$, $f'(x_{k}) = {df_xi:.6f}$"
                    )
                    st.latex(
                        f"x_{{{k+1}}} = {xi:.6f} - \\frac{{{f_xi:.6f}}}{{{df_xi:.6f}}} = {xi_next:.6f}"
                    )
                    st.markdown(f"$E_a = {ea:.2f}\\%$")

                    margen = max(abs(xi_next - xi) * 2.5, 2.5)
                    xp = np.linspace(min(xi, xi_next) - margen, max(xi, xi_next) + margen, 300)
                    yp = [eval_x(pt, formula) for pt in xp]
                    yt = [df_xi * (pt - xi) + f_xi for pt in xp]

                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(x=xp, y=yp, mode="lines", name="f(x)", line=dict(color="#4A90E2", width=2.5))
                    )
                    fig.add_trace(
                        go.Scatter(x=xp, y=yt, mode="lines", name="Tangente", line=dict(color="#e74c3c", dash="dash"))
                    )
                    fig.add_hline(y=0, line_color="gray", line_width=1)
                    fig.add_trace(
                        go.Scatter(
                            x=[xi, xi_next],
                            y=[f_xi, 0],
                            mode="markers+text",
                            name="Puntos",
                            marker=dict(size=9, color=["#c0392b", "#f39c12"]),
                            text=[f"x{k} ({xi:.2f})", f"x{k+1} ({xi_next:.2f})"],
                            textposition="top center",
                        )
                    )
                    fig.update_layout(
                        height=280,
                        margin=dict(l=20, r=20, t=25, b=20),
                        dragmode="zoom",
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"enl_nr_{i}")
                    st.divider()

                    if ea <= tol_raiz or abs(f_xi) < 1e-9:
                        st.success(
                            f"🎉 Raíz aproximada en x = {xi_next:.6f} (E_a = {ea:.2f}%)"
                        )
                        break
                    xi = xi_next
        except Exception as ex:
            st.error(f"Error en ENL: {ex}")


# =====================================================================
# 4. SENL — SISTEMAS DE ECUACIONES NO LINEALES (NEWTON-RAPHSON 2x2)
# =====================================================================
def parcial_auto(x_val, y_val, expr, var):
    """Calcula la derivada parcial respecto a 'x' o 'y' automáticamente."""
    form_limpia = limpiar_formula(expr)
    x_sym, y_sym = sp.symbols("x y")
    target_sym = x_sym if var == "x" else y_sym
    locales = {
        "x": x_sym,
        "y": y_sym,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "sqrt": sp.sqrt,
        "log": lambda u: sp.log(u, 10),
        "ln": sp.log,
        "abs": sp.Abs,
        "e": sp.E,
        "pi": sp.pi,
    }
    try:
        fn_sym = sp.sympify(form_limpia, locals=locales)
        df_sym = sp.diff(fn_sym, target_sym)
        df_fn = sp.lambdify((x_sym, y_sym), df_sym, modules=["numpy"])
        return float(df_fn(x_val, y_val))
    except Exception:
        h = 1e-6
        if var == "x":
            return (eval_xy(x_val + h, y_val, expr) - eval_xy(x_val - h, y_val, expr)) / (2 * h)
        return (eval_xy(x_val, y_val + h, expr) - eval_xy(x_val, y_val - h, expr)) / (2 * h)


with tab_senl:
    st.header("SENL — Sistemas de Ecuaciones No Lineales (2×2)")

    metodo_senl = st.radio(
        "Selecciona el método para SENL:",
        ["Newton-Raphson Multivariable"],
        horizontal=True,
    )
    st.info(
        "Resuelve $f_1(x, y) = 0$ y $f_2(x, y) = 0$ simultáneamente. Las derivadas parciales de la Jacobiana $J(x, y)$ se calculan automáticamente."
    )
    st.latex(
        r"\begin{bmatrix} x_{k+1} \\ y_{k+1} \end{bmatrix} = \begin{bmatrix} x_k \\ y_k \end{bmatrix} - J(x_k, y_k)^{-1} \begin{bmatrix} f_1(x_k, y_k) \\ f_2(x_k, y_k) \end{bmatrix}"
    )

    c_f1, c_f2 = st.columns(2)
    f1_expr = c_f1.text_input(
        "Ecuación f1(x, y) = 0:", value="x^2 + y^2 - 10", key="senl_f1"
    )
    f2_expr = c_f2.text_input(
        "Ecuación f2(x, y) = 0:", value="x - y - 2", key="senl_f2"
    )

    p1, p2, p3, p4 = st.columns(4)
    x0_senl = p1.number_input("x0 inicial:", value=2.0, format="%.4f", key="senl_x0")
    y0_senl = p2.number_input("y0 inicial:", value=1.0, format="%.4f", key="senl_y0")
    tol_senl = p3.number_input("Tolerancia %:", value=0.01, format="%.4f", key="senl_tol")
    max_senl = p4.number_input("Máx Iteraciones:", value=10, step=1, key="senl_max")

    if st.button("Resolver SENL", key="btn_senl"):
        try:
            xk, yk = float(x0_senl), float(y0_senl)
            tray_x, tray_y = [xk], [yk]

            for k in range(int(max_senl)):
                v1 = eval_xy(xk, yk, f1_expr)
                v2 = eval_xy(xk, yk, f2_expr)

                j11 = parcial_auto(xk, yk, f1_expr, "x")
                j12 = parcial_auto(xk, yk, f1_expr, "y")
                j21 = parcial_auto(xk, yk, f2_expr, "x")
                j22 = parcial_auto(xk, yk, f2_expr, "y")

                J = np.array([[j11, j12], [j21, j22]], dtype=float)
                F_vec = np.array([v1, v2], dtype=float)

                if abs(np.linalg.det(J)) < 1e-12:
                    st.error("La matriz Jacobiana es singular (determinante ≈ 0).")
                    break

                delta = np.linalg.solve(J, F_vec)
                x_next = xk - delta[0]
                y_next = yk - delta[1]

                err_x = abs((x_next - xk) / x_next) * 100 if x_next != 0 else abs(x_next - xk) * 100
                err_y = abs((y_next - yk) / y_next) * 100 if y_next != 0 else abs(y_next - yk) * 100
                err_max = max(err_x, err_y)

                st.markdown(f"### Iteración {k+1}")
                st.latex(
                    f"J({xk:.4f}, {yk:.4f}) = {matrix_to_latex(J)} \\quad ; \\quad F({xk:.4f}, {yk:.4f}) = {matrix_to_latex(F_vec)}"
                )
                st.latex(
                    f"\\begin{{bmatrix}} x_{{{k+1}}} \\\\ y_{{{k+1}}} \\end{{bmatrix}} = \\begin{{bmatrix}} {xk:.4f} \\\\ {yk:.4f} \\end{{bmatrix}} - \\begin{{bmatrix}} {delta[0]:.4f} \\\\ {delta[1]:.4f} \\end{{bmatrix}} = \\begin{{bmatrix}} \\mathbf{{{x_next:.4f}}} \\\\ \\mathbf{{{y_next:.4f}}} \\end{{bmatrix}}"
                )
                st.caption(f"Error relativo máximo: {err_max:.4f}%")
                st.divider()

                xk, yk = x_next, y_next
                tray_x.append(xk)
                tray_y.append(yk)

                if err_max <= tol_senl:
                    st.success(
                        f"🎉 Solución SENL: x = {xk:.6f}, y = {yk:.6f} (Error = {err_max:.4f}%)"
                    )
                    break

            fig_s = go.Figure()
            fig_s.add_trace(
                go.Scatter(
                    x=tray_x,
                    y=tray_y,
                    mode="lines+markers+text",
                    name="Trayectoria (x, y)",
                    text=[f"P{i}" for i in range(len(tray_x))],
                    textposition="top center",
                    line=dict(color="#4A90E2", width=2.5),
                    marker=dict(size=8),
                )
            )
            fig_s.update_layout(
                title="Trayectoria de iteraciones en el plano (x, y) — Haz zoom",
                xaxis_title="x",
                yaxis_title="y",
                height=320,
                margin=dict(l=20, r=20, t=40, b=20),
                dragmode="zoom",
            )
            st.plotly_chart(fig_s, use_container_width=True)
        except Exception as ex:
            st.error(f"Error en SENL: {ex}")


# =====================================================================
# 5. EDO — ECUACIONES DIFERENCIALES ORDINARIAS (EULER, HEUN, RK4)
# =====================================================================
with tab_edo:
    st.header("EDO — Ecuaciones Diferenciales Ordinarias")

    metodo_edo = st.radio(
        "Selecciona el método para EDO:",
        ["Euler", "Heun", "Runge-Kutta 4.º Orden"],
        horizontal=True,
    )

    st.caption(
        "💡 Escribe dy/dx = f(x, y) en formato de calculadora: `x + y`, `2xy`, `x^2 - 0.5y`, `e^(-x) - 2y`"
    )
    edo_expr = st.text_input("dy/dx = f(x, y):", value="x + y")

    e1, e2, e3, e4 = st.columns(4)
    x0_edo = e1.number_input("x0 inicial:", value=0.0, format="%.4f", key="edo_x0")
    y0_edo = e2.number_input("y0 inicial:", value=1.0, format="%.4f", key="edo_y0")
    h_edo = e3.number_input(
        "Tamaño de paso h:", value=0.2, min_value=0.0001, format="%.4f", key="edo_h"
    )
    pasos_edo = e4.number_input(
        "Número de pasos:", min_value=1, max_value=100, value=5, step=1, key="edo_pasos"
    )

    if st.button("Resolver EDO"):
        try:
            st.subheader(f"👨‍🏫 Fundamento: {metodo_edo}")
            if metodo_edo == "Euler":
                st.latex(r"y_{i+1} = y_i + h \cdot f(x_i, y_i)")
            elif metodo_edo == "Heun":
                st.latex(
                    r"\tilde{y}_{i+1} = y_i + h \cdot f(x_i, y_i) \quad ; \quad y_{i+1} = y_i + \frac{h}{2}\left[f(x_i, y_i) + f(x_{i+1}, \tilde{y}_{i+1})\right]"
                )
            else:
                st.latex(
                    r"k_1 = f(x_i, y_i), \quad k_2 = f\!\left(x_i + \frac{h}{2}, y_i + \frac{h}{2}k_1\right), \quad k_3 = f\!\left(x_i + \frac{h}{2}, y_i + \frac{h}{2}k_2\right), \quad k_4 = f(x_i + h, y_i + h k_3)"
                )
                st.latex(r"y_{i+1} = y_i + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)")

            xi, yi = float(x0_edo), float(y0_edo)
            xs, ys = [xi], [yi]
            filas_tabla = [
                {"Paso": 0, "x": round(xi, 6), "y": round(yi, 6)}
            ]

            for paso in range(1, int(pasos_edo) + 1):
                x_next = xi + h_edo
                st.markdown(
                    f"### Paso {paso}: de $x_{paso-1} = {xi:.4f}$ a $x_{paso} = {x_next:.4f}$"
                )

                if metodo_edo == "Euler":
                    pend = eval_xy(xi, yi, edo_expr)
                    y_next = yi + h_edo * pend
                    st.latex(
                        f"f({xi:.4f}, {yi:.4f}) = {pend:.4f} \implies y_{{{paso}}} = {yi:.4f} + ({h_edo:.4f})({pend:.4f}) = \mathbf{{{y_next:.4f}}}"
                    )

                elif metodo_edo == "Heun":
                    k1 = eval_xy(xi, yi, edo_expr)
                    y_pred = yi + h_edo * k1
                    k2 = eval_xy(x_next, y_pred, edo_expr)
                    y_next = yi + (h_edo / 2) * (k1 + k2)
                    st.latex(
                        f"k_1 = {k1:.4f}, \quad \tilde{{y}}_{{{paso}}} = {y_pred:.4f}, \quad k_2 = {k2:.4f}"
                    )
                    st.latex(
                        f"y_{{{paso}}} = {yi:.4f} + \\frac{{{h_edo:.4f}}}{{2}}({k1:.4f} + {k2:.4f}) = \mathbf{{{y_next:.4f}}}"
                    )

                else:  # Runge-Kutta 4.º Orden
                    k1 = eval_xy(xi, yi, edo_expr)
                    k2 = eval_xy(
                        xi + h_edo / 2, yi + (h_edo / 2) * k1, edo_expr
                    )
                    k3 = eval_xy(
                        xi + h_edo / 2, yi + (h_edo / 2) * k2, edo_expr
                    )
                    k4 = eval_xy(xi + h_edo, yi + h_edo * k3, edo_expr)
                    y_next = yi + (h_edo / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
                    st.latex(
                        f"k_1 = {k1:.4f}, \quad k_2 = {k2:.4f}, \quad k_3 = {k3:.4f}, \quad k_4 = {k4:.4f}"
                    )
                    st.latex(
                        f"y_{{{paso}}} = {yi:.4f} + \\frac{{{h_edo:.4f}}}{{6}}\\left[{k1:.4f} + 2({k2:.4f}) + 2({k3:.4f}) + {k4:.4f}\\right] = \mathbf{{{y_next:.4f}}}"
                    )

                st.divider()
                xi, yi = x_next, y_next
                xs.append(xi)
                ys.append(yi)
                filas_tabla.append(
                    {"Paso": paso, "x": round(xi, 6), "y": round(yi, 6)}
                )

            st.success(f"🎉 Valor final aproximado: y({xs[-1]:.4f}) = {ys[-1]:.6f}")
            st.dataframe(filas_tabla, use_container_width=True)

            fig_edo = go.Figure()
            fig_edo.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=f"{metodo_edo} (h={h_edo})",
                    line=dict(color="#4A90E2", width=3),
                    marker=dict(size=8),
                )
            )
            fig_edo.update_layout(
                title=f"Solución aproximada con {metodo_edo} (Haz zoom)",
                xaxis_title="x",
                yaxis_title="y(x)",
                height=340,
                margin=dict(l=20, r=20, t=40, b=20),
                dragmode="zoom",
            )
            st.plotly_chart(fig_edo, use_container_width=True)
        except Exception as ex:
            st.error(f"Error en EDO: {ex}")