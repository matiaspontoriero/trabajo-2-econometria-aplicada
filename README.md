# Previsión de pernoctaciones hoteleras en España

El trabajo prevé las pernoctaciones hoteleras mensuales de España en 2025 y compara cuatro modelos con datos que ninguno de ellos ha visto al estimarse. La pregunta es cuál anticipa mejor un año completo cuando la serie tiene una estacionalidad muy marcada y un cierre excepcional en 2020.

La serie es el total nacional de pernoctaciones, extraído del archivo 2074 del INE. Cubre de enero de 2007 a diciembre de 2025, mes a mes. 2026 queda fuera porque ese archivo solo llega hasta septiembre. El entrenamiento usa enero de 2007 a diciembre de 2024. La evaluación es el año 2025 entero, con un horizonte de doce meses. Abril de 2020 registra cero pernoctaciones, por el cierre hotelero de marzo a junio de ese año. Cada modelo trata ese episodio de una forma distinta para que no deforme el patrón estacional con el que se prevé 2025.

El orden del SARIMA, la especificación de Holt-Winters y los hiperparámetros de XGBoost se eligieron con una validación temporal que no usa 2025: ajuste hasta diciembre de 2023 y menor RMSE en 2024. La comparación final se hace solo sobre 2025.

`python main.py` carga la serie, estima los cuatro modelos, calcula los errores y guarda tablas y gráficos en `results/`.

## Modelos

Los cuatro producen la misma cosa: una previsión de los doce meses de 2025. Se diferencian en qué información usan y en cómo construyen el año siguiente.

### Naive estacional

Sirve de referencia. No estima ningún parámetro: repite el último ciclo anual observado. Cualquier modelo más elaborado tiene que mejorar esta repetición para justificar su complejidad. Con esta serie la referencia ya es exigente, porque el perfil de temporada cambia poco de un año a otro.

Si \(T\) es diciembre de 2024, la previsión del mes \(T+h\) es el dato de hace un año:

$$\hat{y}_{T+h}=y_{T+h-12},\qquad h=1,\ldots,12.$$

### SARIMA

Ajusta un SARIMA(0, 1, 1)(0, 1, 0)₁₂. Es una regresión con errores SARIMA:

$$y_t=\beta x_t+u_t,\qquad (1-L)(1-L^{12})u_t=(1+\theta L)\varepsilon_t.$$

\(L\) es el operador de retardo y \(\varepsilon_t\) es ruido blanco. El indicador \(x_t\) vale 1 entre marzo y junio de 2020 y 0 el resto del tiempo, también en 2025, así el cierre no entra en la dinámica habitual. Al desarrollar el operador, la serie que queda es

$$u_t-u_{t-1}-u_{t-12}+u_{t-13}.$$

Esa diferencia quita el nivel y el ciclo anual. El media móvil corrige el residuo del mes anterior. \(\beta\) y \(\theta\) se estiman por máxima verosimilitud. El orden se eligió entre los SARIMA con una diferencia regular, una diferencia estacional, órdenes regulares como máximo 2 y órdenes estacionales como máximo 1.

En el horizonte \(x_{T+h}=0\), de modo que \(\hat{y}_{T+h}=\hat{u}_{T+h}\). La previsión deshace las dos diferencias, pone a cero las innovaciones futuras y conserva la corrección del media móvil solo en el primer mes:

$$\hat{y}_{T+h}=\hat{y}_{T+h-1}+\hat{y}_{T+h-12}-\hat{y}_{T+h-13}+\theta\varepsilon_T\cdot\mathbf{1}\{h=1\}.$$

Si un subíndice es diciembre de 2024 o anterior, entra el dato observado.

### Holt-Winters

Suavizado exponencial aditivo con tendencia amortiguada y estacionalidad de doce meses. La previsión a \(h\) meses es

$$\hat{y}_{T+h\mid T}=\ell_T+(\phi+\phi^2+\cdots+\phi^h)\,b_T+s_{T+h-12},\qquad h=1,\ldots,12,$$

donde \(\ell_T\) es el nivel, \(b_T\) la pendiente y \(s_{T+h-12}\) el factor estacional del mismo mes. Con \(0<\phi<1\), la pendiente pierde fuerza a medida que \(h\) crece.

Dentro de la muestra, los tres componentes se actualizan dando más peso al dato reciente:

$$
\begin{aligned}
\ell_t&=\alpha(y_t-s_{t-12})+(1-\alpha)(\ell_{t-1}+\phi b_{t-1}),\\
b_t&=\beta(\ell_t-\ell_{t-1})+(1-\beta)\phi b_{t-1},\\
s_t&=\gamma(y_t-\ell_{t-1}-\phi b_{t-1})+(1-\gamma)s_{t-12}.
\end{aligned}
$$

\(\alpha\), \(\beta\), \(\gamma\), \(\phi\) y los estados iniciales se estiman minimizando la suma de los errores al cuadrado de un paso. La estacionalidad es aditiva porque abril de 2020 vale cero y la forma multiplicativa no admite ceros. La estimación empieza en enero de 2022, así el cierre no entra en los factores \(s_t\).

### XGBoost

La predicción es la suma de 300 árboles de regresión. Cada árbol tiene profundidad máxima 2 y entra encogido por la tasa de aprendizaje \(\eta=0{,}1\):

$$\hat{y}_t^{(0)}=0,\qquad\hat{y}_t^{(k)}=\hat{y}_t^{(k-1)}+\eta f_k(x_t),\qquad k=1,\ldots,300.$$

El árbol \(f_k\) se ajusta al residuo \(y_t-\hat{y}_t^{(k-1)}\). El criterio es el error cuadrático, con la penalización por defecto sobre el peso de las hojas. El vector de entrada tiene cinco componentes:

$$x_t=\left(y_{t-1},\; y_{t-12},\;\sin\frac{2\pi m_t}{12},\;\cos\frac{2\pi m_t}{12},\; t-t_0\right),$$

donde \(m_t\) es el mes y \(t_0\) es enero de 2007. El seno y el coseno escriben el calendario como un ciclo.

El horizonte se construye de forma recursiva. Si \(F\) es la función ajustada, enero usa el último dato real y, desde febrero,

$$\hat{y}_{T+h}=F\!\left(\hat{y}_{T+h-1},\; y_{T+h-12},\;\sin\frac{2\pi m_{T+h}}{12},\;\cos\frac{2\pi m_{T+h}}{12},\; T+h-t_0\right).$$

En estos doce meses el retardo anual \(y_{T+h-12}\) sigue siendo un valor de 2024. En ningún paso entra el dato real de 2025. Marzo, abril, mayo y junio de 2020 no se usan como meses a predecir en el ajuste, para que el cierre no se aprenda como un mes normal. Esos valores pueden aparecer, aun así, como retardos de meses posteriores.

## Comparación

El error se mide fuera de muestra, sobre los doce meses de 2025, con tres criterios:

- **MAE**: error absoluto medio, en pernoctaciones.
- **RMSE**: raíz del error cuadrático medio. Penaliza más los meses en los que el fallo es grande.
- **MAPE**: error absoluto medio en porcentaje sobre el valor real.

Un error positivo en `results/errores_2025.csv` es una sobreprevisión.

| Modelo | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Naive | 692.966 | 922.693 | 2,52 % |
| SARIMA | 690.411 | 921.283 | 2,52 % |
| Holt-Winters | 731.854 | 913.790 | 2,96 % |
| XGBoost | 1.069.935 | 1.238.380 | 3,93 % |

SARIMA obtiene el menor MAE y el menor MAPE. Holt-Winters obtiene el menor RMSE. El naive queda muy cerca del SARIMA en los tres criterios. XGBoost es el que más se aleja del dato real de 2025.

## Resultados que genera el programa

- `results/previsiones_2025.csv`: valor real de cada mes y previsión de cada modelo.
- `results/errores_2025.csv`: error en niveles y en porcentaje.
- `results/metricas.csv`: MAE, RMSE y MAPE.
- `results/serie_historica.png`: serie completa, con el cierre de 2020 y el corte de 2025.
- `results/perfil_estacional.png`: perfil mensual medio de 2007-2019 y de 2022-2024.
- `results/previsiones_2025.png`: las cuatro previsiones junto al valor real.
- `results/previsiones_por_modelo.png`: cada modelo con los tres años anteriores.
- `results/errores_2025.png`: error porcentual mes a mes.
- `results/metricas.png`: comparación de los tres criterios. El borde negro marca el menor error.
